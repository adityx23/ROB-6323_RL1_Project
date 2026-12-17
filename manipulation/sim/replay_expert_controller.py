"""Replay a saved expert demonstration through the MuJoCo position controller."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import imageio.v2 as imageio
import mujoco
import numpy as np
from sim.collect_pick_place_dataset import DEMOS, TARGET_RATE_HZ
from sim.position_controller import GripperCommand, PositionCommand, UR5ePositionController
from sim.run_mujoco import build_model
from sim.scene_objects import ColoredCube

ROOT = Path(__file__).resolve().parents[1]

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--demo',default='red_center_to_red',choices=[d[0] for d in DEMOS])
 p.add_argument('--record',action='store_true')
 p.add_argument('--output-dir',type=Path,default=ROOT/'outputs'/'controller_replay')
 a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
 item=next(d for d in DEMOS if d[0]==a.demo);name,color,place,y=item
 with np.load(ROOT/'datasets'/'pick_place_v1'/f'{name}.npz') as saved:
  demo={key:saved[key].copy() for key in ('timestamp_s','action_joint_position_rad','gripper_state','phase','cube_position_world_m')}
 cube=ColoredCube(0.0,y,color,name='replay_cube');m=build_model((cube,));d=mujoco.MjData(m)
 mujoco.mj_resetDataKeyframe(m,d,0);mujoco.mj_forward(m,d);ctl=UR5ePositionController(m)
 joint_ids=np.asarray([m.actuator_trnid[i,0] for i in range(6)],dtype=int);qa=m.jnt_qposadr[joint_ids].astype(int)
 cube_jid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,'replay_cube_free');cube_qa=int(m.jnt_qposadr[cube_jid]);cube_bid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'replay_cube')
 renderer=mujoco.Renderer(m,height=480,width=640) if a.record else None
 video_path=a.output_dir/f'{name}_front.mp4';writer=imageio.get_writer(video_path,fps=TARGET_RATE_HZ,codec='libx264',quality=8,macro_block_size=1) if a.record else None
 dt=m.opt.timestep;steps=max(1,round(1/(TARGET_RATE_HZ*dt))); rows=[];cube_track=[];actual_track=[];target_track=[]
 try:
  for k,(stamp,target,grip,phase) in enumerate(zip(demo['timestamp_s'],demo['action_joint_position_rad'],demo['gripper_state'],demo['phase'])):
   ctl.apply(d,PositionCommand(target,GripperCommand(int(grip))))
   n=0 if k==0 else max(1,round((float(stamp)-float(demo['timestamp_s'][k-1]))/dt))
   for _ in range(n):mujoco.mj_step(m,d)
   actual=d.qpos[qa].copy();err=actual-target;cp=d.xpos[cube_bid].copy()
   rows.append({'sample':k,'time_s':float(d.time),'phase':str(phase),'target_joint_rmse_rad':float(np.sqrt(np.mean(err**2))),'target_joint_max_abs_error_rad':float(np.max(np.abs(err))),'cube_x_m':float(cp[0]),'cube_y_m':float(cp[1]),'cube_z_m':float(cp[2]),'target_gripper':int(grip)})
   cube_track.append(cp);actual_track.append(actual);target_track.append(target)
   if writer is not None:
    # Render at 1280x720 for the front observer camera.
    renderer.update_scene(d,camera='observer_overview');writer.append_data(renderer.render())
 finally:
  if writer is not None:writer.close()
  if renderer is not None:renderer.close()
 cube_track=np.asarray(cube_track);actual_track=np.asarray(actual_track);target_track=np.asarray(target_track);err=actual_track-target_track
 with (a.output_dir/'joint_tracking.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
 report={'demo':name,'samples':len(rows),'duration_s':float(d.time),'target_tracking_rmse_rad':float(np.sqrt(np.mean(err**2))),'target_tracking_max_abs_rad':float(np.max(np.abs(err))),'cube_initial_world_m':cube_track[0].tolist(),'cube_final_world_m':cube_track[-1].tolist(),'cube_final_error_vs_expert_m':float(np.linalg.norm(cube_track[-1]-demo['cube_position_world_m'][-1])),'expert_cube_final_world_m':demo['cube_position_world_m'][-1].tolist(),'video':str(video_path.resolve()) if a.record else None,'csv':str((a.output_dir/'joint_tracking.csv').resolve())}
 (a.output_dir/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
