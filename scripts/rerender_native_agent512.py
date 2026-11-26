"""Recover saved static episodes and render native 512px agent cameras.

Original CCTV, map and pose metadata are copied unchanged. Agent images are
rendered from vis_fb, not resized. Reject scene, action, pose or RNG mismatches.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import multiprocessing as mp
import pickle
import shutil
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# This import configures headless pyglet before importing MiniWorld/OpenGL.
from scripts.generate_videos import (
    BiasedWalkV2Policy,
    CORNER_CAMERA_NAMES,
    _render_corner_cameras,
    _wrap_angle_0_2pi,
    build_env,
    write_agent_camera_videos,
)

import cv2
import numpy as np
import torch
from PIL import Image

EPISODES = ('validation/0/0000', 'validation/3/0033',
            'validation/6/0066', 'validation/9/0099')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def frame_stats(reference, rendered):
    if reference.shape != rendered.shape:
        raise ValueError(f'Image size mismatch: {reference.shape} vs {rendered.shape}')
    delta = np.abs(reference.astype(float)-rendered.astype(float))
    mse = np.mean(delta**2)
    return {'mae': float(delta.mean()), 'p99_abs': float(np.quantile(delta,.99)),
            'psnr_db': float(10*np.log10(255**2/mse)) if mse>0 else None,
            'pixel_exact': bool(mse==0)}


def read_samples(path, indices):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f'Cannot decode {path}')
    frames, wanted = {}, set(indices)
    try:
        for i in range(max(indices)+1):
            ok,bgr = cap.read()
            if not ok:
                raise OSError(f'Missing frame {i}: {path}')
            if i in wanted:
                frames[i] = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    finally:
        cap.release()
    return frames


def env_args(count):
    # Match multi-agent-static-with-cctv-dataset.sh and generator defaults.
    return SimpleNamespace(
        env_name='MiniWorld-MovingBlockWorld-v0', top_view=False,
        num_agents=4, agent_mesh='agent_robot', obs_width=64, obs_height=64,
        render_width=512, render_height=512, room_size=16,
        floor_tex='concrete',wall_tex='white',ceil_tex='ceiling_tile_noborder',box_tex=None,
        randomize_box_tex=True,randomize_wall_tex=True,randomize_floor_tex=True,box_and_ball=True,
        box_speed_scale=None,box_allow_overlap=True,agent_box_allow_overlap=True,
        box_random_orientation=False,grid_mode=False,grid_vel_min=-1,grid_vel_max=1,
        grid_cardinal_only=False,num_blocks=count,num_blocks_min=None,num_blocks_max=None,
        ensure_base_palette=True,blocks_static=True,block_torus_wrap=False,
        spawn_wall_buffer=1.0,block_size_xy=.7,block_height=1.5,agent_center_start=False,
        num_static_objects=12,static_object_meshes='office_desk,office_chair,barrel,cone,tree_pine',
        static_object_spacing=3.,turn_step_deg=90.,forward_step=1.,cam_fov_y=60.,
        even_lighting=False,no_time_limit=True,domain_rand=False,heading_zero=True,
    )


def seed_for(episode):
    split,block,item = episode.split('/')
    if split!='validation':
        raise ValueError('This replay uses the validated static dataset validation seed')
    return 16123 + int(block)*100 + int(item)


def initialize(seed,count):
    env = build_env(env_args(count))
    env.reset(seed=seed)
    for agent in env.unwrapped.agents:
        agent.dir = 0.
    return env


def poses(world):
    return np.stack([a.pos for a in world.agents]), np.array([a.dir for a in world.agents])


def check_candidate(connection, source, target, seed, count):
    # MiniWorld close() does not release headless GL contexts. Isolate candidates
    # so rejected worlds cannot leave context-bound textures in the next world.
    try:
        torch.set_num_threads(2)
        env=initialize(seed,count)
        position,_=poses(env.unwrapped)
        mismatch=float(np.max(np.abs(position-target)))
        record={'num_blocks':count,'initial_pose_max_abs_error':mismatch}
        if mismatch<=1e-5:
            original_map=np.asarray(Image.open(source/'multi_map_2d.png').convert('RGB'))
            rendered_map=env.unwrapped.render_top_view(env.unwrapped.vis_fb,render_agent=True)
            record['initial_map']=frame_stats(original_map,rendered_map)
        connection.send(record)
    except Exception:
        connection.send({'error':traceback.format_exc(),'num_blocks':count})
    finally:
        connection.close()


def recover(source, payload, seed, map_tolerance):
    attempts=[]
    target=payload['multi_agent_pos'][0].numpy()
    context=mp.get_context('spawn')
    for count in range(6,11):
        print(f'{source.name}: checking seed={seed}, blocks={count} in isolated process',flush=True)
        receiver,sender=context.Pipe(duplex=False)
        process=context.Process(target=check_candidate,args=(sender,source,target,seed,count))
        process.start()
        sender.close()
        process.join(timeout=120)
        if process.is_alive():
            process.terminate()
            process.join()
            raise RuntimeError(f'Candidate blocks={count} exceeded 120 seconds')
        if process.exitcode!=0 or not receiver.poll():
            raise RuntimeError(f'Candidate blocks={count} exited with code {process.exitcode}, no valid result')
        record=receiver.recv()
        receiver.close()
        attempts.append(record)
        print(f'{source.name}: candidate {record}',flush=True)
        if 'error' in record:
            raise RuntimeError(record['error'])
        if record['initial_pose_max_abs_error']>1e-5:
            continue
        if record['initial_map']['mae']>map_tolerance:
            raise RuntimeError(f'Pose-matching candidate has a different map: {record}')
        return initialize(seed,count),count,attempts
    raise RuntimeError(f'No original scene match for seed {seed}: {attempts}')


def replay(episode,args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    source=args.source/episode
    destination=args.output/episode
    if destination.exists():
        raise FileExistsError(f'Refusing to overwrite derived episode: {destination}')
    payload=torch.load(source/'multi_actions.pt',map_location='cpu',weights_only=True)
    steps=len(payload['actions'])
    sampled=sorted(set([0,steps//4,steps//2,3*steps//4,steps-1]))
    source_agent=[read_samples(source/f'multi_agent_{a}_rgb.mp4',sampled) for a in range(4)]
    source_cctv=[read_samples(source/f'multi_corner_{name}.mp4',sampled) for name in CORNER_CAMERA_NAMES]
    seed=seed_for(episode)
    env,count,attempts=recover(source,payload,seed,args.map_mae_tolerance)
    world=env.unwrapped
    primary=world.agent
    policies=[]
    for agent in world.agents:
        world.agent=agent
        policies.append(BiasedWalkV2Policy(env,forward_prob=.9,observe_steps=5))
    world.agent=primary
    frames=[]
    position_max,heading_max=0.,0.
    agent_checks,cctv_checks={},{}
    try:
        for t in range(steps):
            position,heading=poses(world)
            pe=float(np.max(np.abs(position-payload['multi_agent_pos'][t].numpy())))
            he=float(np.max(np.abs(np.angle(np.exp(1j*(heading-payload['multi_agent_dir'][t].numpy()))))))
            position_max=max(position_max,pe)
            heading_max=max(heading_max,he)
            if pe>1e-5 or he>1e-5:
                raise RuntimeError(f'{episode} frame {t}: source pose mismatch, position {pe}, heading {he}')
            before=copy.deepcopy(world.np_random.bit_generator.state)
            native=world.render_agent_views(frame_buffer=world.vis_fb)
            if native.shape!=(4,512,512,3):
                raise ValueError(f'Not native 512px camera images: {native.shape}')
            if pickle.dumps(before)!=pickle.dumps(world.np_random.bit_generator.state):
                raise RuntimeError('High-resolution rendering changed the environment RNG')
            frames.append(native)
            if t in sampled:
                low=world.render_agent_views(frame_buffer=world.obs_fb)
                cctv=_render_corner_cameras(env,8.,1.,60.)
                agent_checks[str(t)]=[frame_stats(source_agent[a][t],low[a]) for a in range(4)]
                cctv_checks[str(t)]=[frame_stats(source_cctv[a][t],cctv[a]) for a in range(4)]
                if any(s['mae']>args.video_mae_tolerance for s in agent_checks[str(t)]+cctv_checks[str(t)]):
                    raise RuntimeError(f'{episode} frame {t}: rerender differs from original source video')
            if pickle.dumps(before)!=pickle.dumps(world.np_random.bit_generator.state):
                raise RuntimeError('Rendering verification changed environment RNG')
            rendered_position,rendered_heading=poses(world)
            if not np.array_equal(position,rendered_position) or not np.array_equal(heading,rendered_heading):
                raise RuntimeError('Rendering changed an agent pose')
            chosen=[]
            for agent,policy in zip(world.agents,policies):
                world.agent=agent
                chosen.append(policy.action(t))
            world.agent=primary
            saved=payload['actions'][t].numpy()
            if not np.array_equal(chosen,saved):
                raise RuntimeError(f'{episode} frame {t}: policy/action mismatch: {chosen} vs {saved.tolist()}')
            env.step(saved)
            for agent in world.agents:
                agent.dir=_wrap_angle_0_2pi(agent.dir)
            if t%30==0 or t==steps-1:
                print(f'{episode}: native agent512 {t+1}/{steps}; seed={seed}, blocks={count}',flush=True)
        destination.mkdir(parents=True)
        copied={}
        for name in ['multi_actions.pt','multi_map_2d.png']+[f'multi_corner_{n}.mp4' for n in CORNER_CAMERA_NAMES]:
            shutil.copy2(source/name,destination/name)
            src_hash,dst_hash=sha256(source/name),sha256(destination/name)
            if src_hash!=dst_hash:
                raise RuntimeError(f'Copy changed original bytes: {name}')
            copied[name]=src_hash
        write_agent_camera_videos(str(destination/'multi'),np.stack(frames),include_montage=False)
        # Save source resolution comparisons for all sampled times and agents.
        sample_dir=destination/'resolution_frames'
        sample_dir.mkdir()
        for t in sampled:
            for a in range(4):
                Image.fromarray(source_agent[a][t]).save(sample_dir/f'agent_{a}_frame_{t:03d}_source64.png')
                Image.fromarray(frames[t][a]).save(sample_dir/f'agent_{a}_frame_{t:03d}_native512.png')
        manifest={
            'episode':episode,'source':str(source),'environment_seed':seed,'recovered_num_blocks':count,
            'candidate_checks':attempts,'native_agent_image_hw':[512,512],'cctv_image_hw':[512,512],
            'simulation_obs_hw':[64,64],'render_buffer':'world.vis_fb, same as CCTV; not resized',
            'frame_count':steps,'fps':15,'agent_pose_max_abs_difference':position_max,
            'agent_heading_max_abs_difference_radians':heading_max,'all_policy_actions_match':True,
            'render_rng_unchanged':True,'render_poses_unchanged':True,
            'map_match_mae_tolerance':args.map_mae_tolerance,
            'video_match_mae_tolerance':args.video_mae_tolerance,
            'source_agent64_frame_checks':agent_checks,
            'source_cctv_frame_checks':cctv_checks,'copied_source_sha256':copied,
            'sampling_note':'vis_fb requests 16 MSAA samples; obs_fb requests 8; actual driver may clamp/disable',
        }
        (destination/'rerender_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        (destination/'COMPLETE').write_text('Native512 replay and source equivalence checks passed.\n')
        print(f'{episode}: COMPLETE; GT position max difference {position_max:.3g}',flush=True)
    finally:
        env.close()


def verify_existing(episode,args):
    source,destination=args.source/episode,args.output/episode
    if not (destination/'COMPLETE').is_file():
        raise RuntimeError(f'Existing episode is incomplete; will not overwrite: {destination}')
    manifest=json.loads((destination/'rerender_manifest.json').read_text())
    payload=torch.load(source/'multi_actions.pt',map_location='cpu',weights_only=True)
    if manifest['episode']!=episode or Path(manifest['source']).resolve()!=source:
        raise ValueError(f'Replay provenance mismatch: {episode}')
    if manifest['frame_count']!=len(payload['actions']) or manifest['native_agent_image_hw']!=[512,512]:
        raise ValueError(f'Replay dimensions/frame count mismatch: {episode}')
    if manifest['agent_pose_max_abs_difference']>1e-5 or manifest['agent_heading_max_abs_difference_radians']>1e-5:
        raise ValueError(f'Replay GT mismatch: {episode}')
    for field in ['all_policy_actions_match','render_rng_unchanged','render_poses_unchanged']:
        if manifest[field] is not True:
            raise ValueError(f'Replay verification failed: {episode}: {field}')
    expected=['multi_actions.pt','multi_map_2d.png']+[f'multi_corner_{n}.mp4' for n in CORNER_CAMERA_NAMES]
    if set(manifest['copied_source_sha256'])!=set(expected):
        raise ValueError(f'Incomplete source copy manifest: {episode}')
    for name,digest in manifest['copied_source_sha256'].items():
        if sha256(source/name)!=digest or sha256(destination/name)!=digest:
            raise ValueError(f'Copied source has changed: {episode}: {name}')
    for a in range(4):
        cap=cv2.VideoCapture(str(destination/f'multi_agent_{a}_rgb.mp4'))
        try:
            if not cap.isOpened() or (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))!=(512,512):
                raise ValueError(f'Invalid native video: {episode}: agent {a}')
            if abs(cap.get(cv2.CAP_PROP_FPS)-15)>1e-3:
                raise ValueError(f'Invalid video FPS: {episode}: agent {a}')
            frames=0
            while True:
                ok,_=cap.read()
                if not ok:
                    break
                frames+=1
            if frames!=manifest['frame_count']:
                raise ValueError(f'Truncated native video: {episode}: agent {a}: {frames}')
        finally:
            cap.release()
    print(f'{episode}: existing native512 episode verified',flush=True)


def worker(episode,args):
    error_path=args.output/f'{episode.replace("/","_")}_error.txt'
    error_path.unlink(missing_ok=True)
    try:
        replay(episode,args)
    except Exception:
        (args.output/f'{episode.replace("/","_")}_error.txt').write_text(traceback.format_exc())
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT/'out/multi_512_static_dataset_validated_10k')
    parser.add_argument('--output',type=Path,default=ROOT/'out/validation_native_agent512')
    parser.add_argument('--episodes',nargs='+',default=list(EPISODES))
    parser.add_argument('--resume',action='store_true',help='Verify and reuse completed episodes; refuse partial outputs')
    parser.add_argument('--map-mae-tolerance',type=float,default=1.)
    parser.add_argument('--video-mae-tolerance',type=float,default=4.)
    args=parser.parse_args()
    args.source,args.output=args.source.resolve(),args.output.resolve()
    if args.output==args.source or args.source in args.output.parents or args.output in args.source.parents:
        raise ValueError('Output and source dataset trees must be disjoint')
    if ROOT/'out' not in args.output.parents:
        raise ValueError('Derived dataset must stay inside Miniworld-static-eye/out')
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'COMPLETE').exists() or (args.output/'metadata').exists():
        raise FileExistsError('Refusing to reuse a published derived dataset')
    source_index=torch.load(args.source/'metadata/validation.pt',map_location='cpu',weights_only=True)
    indexed={e['id'] for e in source_index['episodes']}
    if len(set(args.episodes))!=len(args.episodes) or any(e not in indexed for e in args.episodes):
        raise ValueError('Episodes must be unique IDs from the saved validation index')
    pending=[]
    for episode in args.episodes:
        if (args.output/episode).exists():
            if not args.resume:
                raise FileExistsError('Use --resume to verify completed episodes; no overwrite is allowed')
            verify_existing(episode,args)
        else:
            pending.append(episode)
    context=mp.get_context('spawn')
    processes=[]
    for episode in pending:
        process=context.Process(target=worker,args=(episode,args))
        process.start()
        processes.append((episode,process))
    for episode,process in processes:
        process.join()
        print(f'{episode}: worker exit code {process.exitcode}',flush=True)
    if any(process.exitcode!=0 for _,process in processes):
        raise RuntimeError('Replay failed; inspect worker exit codes and fresh episode error files. No evaluation index was published.')
    for episode in args.episodes:
        verify_existing(episode,args)
    index={**source_index,'episodes':[e for e in source_index['episodes'] if e['id'] in args.episodes]}
    if len(index['episodes'])!=len(args.episodes):
        raise RuntimeError('Requested episode missing from source index')
    metadata=args.output/'metadata'
    metadata.mkdir(exist_ok=True)
    torch.save(index,metadata/'validation.pt.tmp')
    (metadata/'validation.pt.tmp').replace(metadata/'validation.pt')
    (args.output/'COMPLETE').write_text('All native512 episodes verified; validation index ready.\n')
    print('All native agent512 episodes completed and indexed.',flush=True)


if __name__=='__main__':
    main()
