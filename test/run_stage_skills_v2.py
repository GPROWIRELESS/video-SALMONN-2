#!/usr/bin/env python3
"""Fresh V1-format stage segmentation followed by additive V2 assessment."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from generate_prompts_v2 import assert_preserved

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT.parent/'test'
RUN=ROOT/'test/results/pro32b_skills_tables_v2'
SEG=ROOT/'test/results/pro32b_timeline_v2'


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render-only',action='store_true')
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    assert_preserved()
    RUN.mkdir(parents=True,exist_ok=True); SEG.mkdir(parents=True,exist_ok=True)
    files=['prompts_v2.txt','skill_prompt_v2.txt','skill_prompt_tables_v2.txt','skill_rubric_tables_v2.json']
    signature={name:digest(ROOT/'test'/name) for name in files}
    signature['video']=digest(DATA/'test.mp4')
    config=RUN/'pipeline_config.json'
    if config.exists() and json.loads(config.read_text())['input_hashes']!=signature:
        raise ValueError('Existing new V2 run has different prompt/input hashes; refusing to mix results')
    config.write_text(json.dumps(dict(input_hashes=signature,segmentation_run=str(SEG),assessment_run=str(RUN)),indent=2)+'\n')
    previous=RUN/'previous_outputs_sha256.json'
    if not previous.exists():
        paths=list(DATA.glob('*SALMONN*.json'))+list(DATA.glob('*SALMONN*.mp4'))
        paths+=list((ROOT/'test/results/pro32b_skills_tables_v1').glob('FULL_VIDEO*.mp4'))
        previous.write_text(json.dumps({str(p):digest(p) for p in paths if 'tables_v2' not in p.name and 'segmentation_v2' not in p.name},indent=2)+'\n')
    segment_json=DATA/'video-SALMONN-2-Pro-32B_segmentation_v2.json'
    assessment_json=DATA/'video-SALMONN-2-Pro-32B_10fps_skills_tables_v2.json'
    if not args.render_only and not args.prepare_only:
        if not segment_json.exists():
            print('PASS 1: fresh whole-video segmentation with original reach/transfer definitions',flush=True)
            command=[sys.executable,'-u',str(ROOT/'test/infer_ring_timeline.py'),'--video',str(DATA/'test.mp4'),
                     '--prompts',str(ROOT/'test/prompts_v2.txt'),'--output',str(segment_json),'--run-dir',str(SEG),
                     '--fps','10','--resolution','256','192','--mlp-chunk-tokens','4096']
            with (SEG/'run.log').open('a') as log:
                subprocess.run(command,check=True,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if not (SEG/'raw_response.txt').exists(): raise RuntimeError('Missing V2 segmentation raw response')
    command=[sys.executable,'-u',str(ROOT/'test/assess_stage_skills_v2.py')]
    if args.prepare_only:
        print('Generated prompts validated. Fresh segmentation has not run yet.',flush=True)
        return
    if args.render_only: command.append('--render-only')
    print('PASS 2: V1-format per-stage table assessment with additive behavioral detail',flush=True)
    with (RUN/'run.log').open('a') as log:
        subprocess.run(command,check=True,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    for path,expected in json.loads(previous.read_text()).items():
        if digest(Path(path))!=expected: raise RuntimeError('Previous output changed: '+path)
    shared=DATA/'video-SALMONN-2-Pro-32B_10fps_skills_tables_v2_timeline.mp4'
    local=RUN/'FULL_VIDEO_tables_v2.mp4'
    if digest(shared)!=digest(local): raise RuntimeError('Full-video checksum mismatch')
    print('Completed. Previous outputs unchanged.',flush=True)
    print('FULL VIDEO:',local,flush=True)
    print('ASSESSMENT:',assessment_json,flush=True)


if __name__=='__main__': main()
