"""Compare ACT predictions with expert targets in teacher-forced and free runs."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import mujoco,numpy as np
from sim.act_adapter import CAMERA_NAMES,ROOT,load_adapter
from sim.position_controller import GripperCommand,PositionCommand,UR5ePositionController
from sim.run_mujoco import build_model
from sim.scene_objects import ColoredCube

def write_csv(path,rows):
 with path.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints'/'act_ur5e_bs4_100ep'/'policy_epoch_100.pt');p.add_argument('--demo',default='red_center_to_red');p.add_argument('--steps',type=int,default=32);p.add_argument('--output-dir',type=Path,default=ROOT/'outputs'/'act_prediction_diagnostic');p.add_argument('--device',default='cuda');a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
 with np.load(ROOT/'datasets'/'pick_place_v1'/f'{a.demo}.npz') as f: demo={k:f[k].copy() for k in ('timestamp_s','action_joint_position_rad','joint_position_rad','gripper_state','phase','image_observer_overview','image_observer_side','image_gripper_robot_rgbd')}
 policy=load_adapter(a.checkpoint,a.device);m=build_model((ColoredCube(0.0,0.0,'red',name='diagnostic_cube'),));d=mujoco.MjData(m);renderer=mujoco.Renderer(m,height=128,width=128);ctl=UR5ePositionController(m)
 jids=np.asarray([m.actuator_trnid[i,0] for i in range(6)],dtype=int);qa=m.jnt_qposadr[jids].astype(int);dt=m.opt.timestep;nstep=max(1,round(0.08/dt));limit=min(a.steps,len(demo['timestamp_s']))
 def world_images():
  out={}
  for cam,name in zip(CAMERA_NAMES,('observer_overview','observer_side','gripper_robot_rgbd')):
   renderer.update_scene(d,camera=name);out[cam]=renderer.render().copy()
  return out
 def expert_images(k):return {'front':demo['image_observer_overview'][k],'side':demo['image_observer_side'][k],'wrist':demo['image_gripper_robot_rgbd'][k]}
 teacher_rows=[];teacher_first={};free_rows=[];free_first=[]
 try:
  # Teacher-forced: advance using expert actions, compare both image sources.
  mujoco.mj_resetDataKeyframe(m,d,0);mujoco.mj_forward(m,d)
  for k in range(limit):
   q=d.qpos[qa].copy();g=float(demo['gripper_state'][k]);pd=policy.predict_chunk(expert_images(k),q,g);pw=policy.predict_chunk(world_images(),q,g);ex=demo['action_joint_position_rad'][k]
   teacher_rows.append({'step':k,'time_s':float(demo['timestamp_s'][k]),'phase':str(demo['phase'][k]),'expert_rmse_demo_images_rad':float(np.sqrt(np.mean((pd[0,:6]-ex)**2))),'expert_rmse_eval_images_rad':float(np.sqrt(np.mean((pw[0,:6]-ex)**2))),**{f'expert_j{i+1}_rad':float(ex[i]) for i in range(6)},**{f'pred_demo_j{i+1}_rad':float(pd[0,i]) for i in range(6)},**{f'pred_eval_j{i+1}_rad':float(pw[0,i]) for i in range(6)}})
   if k==0:teacher_first={'demo_images':pd.tolist(),'eval_scene_images':pw.tolist()}
   ctl.apply(d,PositionCommand(demo['action_joint_position_rad'][k],GripperCommand(int(demo['gripper_state'][k]))))
   if k+1<limit:
    for _ in range(nstep):mujoco.mj_step(m,d)
  # Free run: ACT controls each 80 ms step; compare to expert action at matching timestamp.
  mujoco.mj_resetDataKeyframe(m,d,0);mujoco.mj_forward(m,d);g=0.0
  for k in range(limit):
   q=d.qpos[qa].copy();pred=policy.predict_chunk(world_images(),q,g);act=pred[0];ex=demo['action_joint_position_rad'][k];err=act[:6]-ex;cp=d.xpos[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'diagnostic_cube')].copy()
   row={'step':k,'time_s':float(d.time),'expert_phase':str(demo['phase'][k]),'gripper_action':int(act[6]),'pred_expert_rmse_rad':float(np.sqrt(np.mean(err**2))),'pred_expert_max_abs_rad':float(np.max(np.abs(err))),'pred_measured_delta_norm_rad':float(np.linalg.norm(act[:6]-q)),'cube_x_m':float(cp[0]),'cube_y_m':float(cp[1]),'cube_z_m':float(cp[2])}
   for i in range(6):row[f'measured_j{i+1}_rad']=float(q[i]);row[f'expert_j{i+1}_rad']=float(ex[i]);row[f'pred_j{i+1}_rad']=float(act[i])
   free_rows.append(row)
   if k<4:free_first.append({'step':k,'prediction_chunk':pred.tolist()})
   ctl.apply(d,policy.to_position_command(act));g=float(act[6])
   for _ in range(nstep):mujoco.mj_step(m,d)
 finally:renderer.close()
 write_csv(a.output_dir/'teacher_forced_predictions.csv',teacher_rows);write_csv(a.output_dir/'free_run_predictions.csv',free_rows)
 (a.output_dir/'first_teacher_forced_chunks.json').write_text(json.dumps(teacher_first,indent=2),encoding='utf-8');(a.output_dir/'first_free_run_chunks.json').write_text(json.dumps(free_first,indent=2),encoding='utf-8')
 pred_err=np.asarray([r['pred_expert_rmse_rad'] for r in free_rows]);first_bad=next((r for r in free_rows if r['pred_expert_rmse_rad']>0.10),None)
 report={'checkpoint':str(a.checkpoint.resolve()),'demo':a.demo,'steps_compared':limit,'initial_expert_action_rad':demo['action_joint_position_rad'][0,:6].tolist(),'first_teacher_forced_prediction_demo_images_rad':teacher_first['demo_images'][0][:6],'first_teacher_forced_prediction_eval_images_rad':teacher_first['eval_scene_images'][0][:6],'teacher_forced_first_step_rmse_demo_rad':teacher_rows[0]['expert_rmse_demo_images_rad'],'teacher_forced_first_step_rmse_eval_rad':teacher_rows[0]['expert_rmse_eval_images_rad'],'teacher_forced_mean_rmse_demo_rad':float(np.mean([r['expert_rmse_demo_images_rad'] for r in teacher_rows])),'teacher_forced_mean_rmse_eval_rad':float(np.mean([r['expert_rmse_eval_images_rad'] for r in teacher_rows])),'free_run_mean_pred_vs_expert_rmse_rad':float(pred_err.mean()),'free_run_max_pred_vs_expert_rmse_rad':float(pred_err.max()),'first_free_run_step_over_0p10_rad':first_bad['step'] if first_bad else None,'free_run_final_joint_state_rad':[free_rows[-1][f'measured_j{i}_rad'] for i in range(1,7)],'free_run_final_cube_position_m':[free_rows[-1][k] for k in ('cube_x_m','cube_y_m','cube_z_m')],'teacher_forced_csv':str((a.output_dir/'teacher_forced_predictions.csv').resolve()),'free_run_csv':str((a.output_dir/'free_run_predictions.csv').resolve()),'free_run_chunks':str((a.output_dir/'first_free_run_chunks.json').resolve())}
 (a.output_dir/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
