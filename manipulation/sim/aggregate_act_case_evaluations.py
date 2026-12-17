"""Combine per-case ACT evaluation summaries and full step logs."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np
from sim.collect_pick_place_dataset import DEMOS
from sim.act_adapter import ROOT

def read_csv(path):
 with path.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--results-root',type=Path,default=ROOT/'outputs'/'evaluations'/'act_ur5e_bs4_100ep_lossfix_ensemble_six_cases');args=ap.parse_args();all_episodes=[];all_steps=[];case_summaries=[];summaries=[]
 for case_name,*_ in DEMOS:
  folder=args.results_root/case_name;result_path=folder/'results.json'
  if not result_path.is_file():raise FileNotFoundError(f'Missing case result: {result_path}')
  result=json.loads(result_path.read_text(encoding='utf-8'));summaries.append(result);all_episodes.extend(result['episodes'])
  step_path=folder/'step_diagnostics.csv'
  if step_path.is_file():all_steps.extend(read_csv(step_path))
  eps=result['episodes'];case_summaries.append({'case_name':case_name,'target_area':result['target_area'],'episodes':len(eps),'successes':sum(bool(e['success']) for e in eps),'success_rate':float(np.mean([e['success'] for e in eps])),'lifted':sum(bool(e['block_lifted_from_table']) for e in eps),'left_black':sum(bool(e['block_left_black_area']) for e in eps),'entered_target':sum(bool(e['block_entered_target_area']) for e in eps),'robot_block_contact_episodes':sum(e['robot_block_contact_instance_count']>0 for e in eps),'robot_table_contact_episodes':sum(e['robot_table_contact_instance_count']>0 for e in eps),'mean_duration_s':float(np.mean([e['duration_s'] for e in eps])),'mean_max_planar_displacement_m':float(np.mean([e['max_block_planar_displacement_m'] for e in eps]))})
 args.results_root.mkdir(parents=True,exist_ok=True);total=len(all_episodes)
 overall={'checkpoint':summaries[0]['checkpoint'],'episodes_requested':total,'episodes_completed':total,'successes':sum(bool(e['success']) for e in all_episodes),'success_rate':float(np.mean([e['success'] for e in all_episodes])),'lifted_count':sum(bool(e['block_lifted_from_table']) for e in all_episodes),'left_black_area_count':sum(bool(e['block_left_black_area']) for e in all_episodes),'entered_target_area_count':sum(bool(e['block_entered_target_area']) for e in all_episodes),'gripper_lookahead_steps':summaries[0]['gripper_lookahead_steps'],'case_summaries':case_summaries,'episodes':all_episodes}
 (args.results_root/'overall_results.json').write_text(json.dumps(overall,indent=2),encoding='utf-8')
 for filename,rows in [('episodes.csv',all_episodes),('step_diagnostics.csv',all_steps),('case_summary.csv',case_summaries)]:
  if rows:
   fields=[]
   for row in rows:
    for key in row:
     if key not in fields:fields.append(key)
   with (args.results_root/filename).open('w',newline='',encoding='utf-8') as f:
    writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
 print(json.dumps({k:overall[k] for k in ('episodes_requested','episodes_completed','successes','success_rate','lifted_count','left_black_area_count','entered_target_area_count','gripper_lookahead_steps')},indent=2))
 for row in case_summaries:print(row)
 print(f'Combined results: {args.results_root / "overall_results.json"}')
 print(f'Combined episodes: {args.results_root / "episodes.csv"}')
 print(f'Combined step log: {args.results_root / "step_diagnostics.csv"}')

if __name__=='__main__':main()
