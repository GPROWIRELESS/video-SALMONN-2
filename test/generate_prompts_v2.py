#!/usr/bin/env python3
"""Generate additive V2 prompts; original requirements and rubric values remain intact."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_DETAILS = Path('/home/yxl3527/.codex/attachments/06e802d2-162c-46e5-9a45-e66d15393198/Pasted text.txt')

BRIDGE = '''
V2 ADDITIVE GUIDANCE CONTRACT
The original requirements above remain mandatory. The additional observer text below supplies behavioral detail only.
It must not replace the original stage definitions, score dimensions, per-criterion anchors, scope exclusions, timestamp constraints, word limits, JSON requirements or evidence requirements.
Map spatial precision to accuracy/depth_perception; coordination to bimanual_dexterity; handling to accuracy/stability/completion_quality/instrument_handling; motion economy to economy/efficiency/time_and_motion; preparation to flow_of_operation; workspace control to robotic_control.
Use error recognition/correction as explanatory evidence within existing metrics, not a replacement numerical rubric. If no error occurs, say error recovery is not evaluable.
The tissue/force, instrument knowledge, assistant and procedure knowledge exclusions remain unchanged. Describe visible contact consequences qualitatively without inferring force or assigning a new material-handling grade.
The appended generic 1-5 descriptions are explanatory only; the original criterion-specific anchors remain authoritative.
Do not add new top-level stage categories or replace the original two-table score system with eight new scores.
'''

DETAIL_HEADER = '\nADDITIONAL OBSERVER DETAIL (verbatim user text; interpreted under the original contract):\n'

CORE_OUTPUT = '''
V2 CORE OUTPUT EXTENSION
Keep every original top-level field and its meaning: status, scores (accuracy, economy, stability, completion_quality), evidence, summary, feedback, limitations.
The original 1-3 concise evidence entries and all original word limits remain mandatory.
Additional detail is descriptive; do not replace this four-score JSON with the appended observer text's eight-dimension scoring system.
'''

TABLE_OUTPUT = '''
V2 OUTPUT COMPATIBILITY CONTRACT (mandatory)
Return the original V1 table-assessment JSON with the original fields: status, metric_assessments (exactly the original seven evaluable criteria), evidence (1-3 concise entries), summary, feedback, limitations.
Keep every original reason/evidence/summary word limit and timestamp requirement. Five original scope exclusions remain N/E and are filled by the application, exactly as V1.
To preserve the original skill_prompt.txt requirements as well, add base_skill_assessment containing its COMPLETE original JSON object: status, scores {accuracy,economy,stability,completion_quality}, evidence (1-3 entries), summary, feedback, limitations.
This namespace preserves the original four-score contract without changing the V1 table score fields. Both statuses must agree; non-scorable statuses require all scores null.
Add task_identification: {"task":"visible task","observed_stage":"observed phase","objective":"visible manipulation objective"}.
Add behavioral_observations: 1-3 salient entries when visible, or [] if no behavior can be assessed. Each entry has start_seconds, end_seconds (CLIP-LOCAL, within target), task_phase, observation (<=24 words), skill_dimension (one of A,B,C,D,E,F,G,H), interpretation (<=20 words), valence (proficient/less_proficient/neutral/ambiguous), confidence (high/medium/low), evidence_ids (0-based references to original evidence entries).
Do not invent observations to fill every dimension. These are descriptive lenses; original numeric criteria remain unchanged.
Add detailed_summary with concise text for proficient_behaviors, opportunities_for_improvement, recurring_patterns, coaching_recommendations, limitations (each <=25 words).
The original summary/feedback/limitations remain strings of <=25 words. Additional fields supplement them; they do not replace them.
MANDATORY SELF-CHECK: each non-null table score MUST have a nonempty evidence_ids list that actually supports the score. Use score=null, a specific N/E reason, and evidence_ids=[] when evidence or coordination opportunity is absent. Never assign 3 as a placeholder for an unobserved skill.
If bimanual coordination has no meaningful opportunity, bimanual_dexterity MUST be {"score":null,"reason":"No meaningful coordination opportunity is visible.","evidence_ids":[]}.
Return valid JSON only. Use actual category values, never literal strings containing alternatives separated by '|'.
'''

SEGMENT_OUTPUT = '''
V2 SEGMENTATION PASS BOUNDARY
This is the segmentation pass only. Preserve the original plain-text maneuver/action output exactly, including only reach-ring and transfer-ring actions.
Use the added behavioral detail solely to inspect visible boundaries, grasp acquisition, transport/release, corrections and uncertainty.
Do not output assessment JSON, scores, coaching sections, new phase categories or episode-based segmentation in this pass. The skill assessment instructions are applied separately to each predicted action in the second pass.
'''


def generate(details_path=DEFAULT_DETAILS):
    details = details_path.read_text(encoding='utf-8')
    originals = {name: (HERE/name).read_text(encoding='utf-8') for name in
                 ('skill_prompt.txt','skill_prompt_tables.txt','prompts.txt')}
    # Each original prompt and the full attachment appear verbatim; additions resolve only new-text conflicts.
    outputs = {
        'skill_details_v2.txt': details,
        'skill_prompt_v2.txt': originals['skill_prompt.txt'] + '\n' + BRIDGE + DETAIL_HEADER + details + '\n' + CORE_OUTPUT,
        'skill_prompt_tables_v2.txt': originals['skill_prompt_tables.txt'] + '\nORIGINAL FOUR-CRITERION CONTRACT (preserved; output under base_skill_assessment):\n'
             + originals['skill_prompt.txt'] + '\n' + BRIDGE + DETAIL_HEADER + details + '\n' + TABLE_OUTPUT,
        'prompts_v2.txt': originals['prompts.txt'] + '\n' + BRIDGE + DETAIL_HEADER + details + '\n' + SEGMENT_OUTPUT
            + '\nRequired response begins with Overall context: followed by Chronological plan and the original (maneuver-01 ...) blocks. No JSON scoring object in this pass.\n',
    }
    outputs['skill_prompt_tables_v2.txt'] = (originals['skill_prompt_tables.txt']
        + '\nORIGINAL CORE SKILL CONTRACT, WITH ADDITIVE DETAIL (apply inside base_skill_assessment):\n'
        + outputs['skill_prompt_v2.txt'] + '\n' + TABLE_OUTPUT)
    base = json.loads((HERE/'skill_rubric_tables.json').read_text())
    rubric = copy.deepcopy(base)
    mapping = {'depth_perception':['A'], 'bimanual_dexterity':['B'], 'efficiency':['D'],
               'force_sensitivity':['E'], 'robotic_control':['G'], 'respect_for_tissue':['E'],
               'time_and_motion':['D'], 'instrument_handling':['C'], 'knowledge_of_instruments':[],
               'use_of_assistants':[], 'flow_of_operation':['F','H'], 'knowledge_of_specific_procedure':[]}
    for group in rubric['groups']:
        for metric in group['metrics']:
            metric['v2_observation_sections'] = mapping[metric['id']]
    rubric['v2_additional_guidance'] = dict(source_file='skill_details_v2.txt',
        source_sha256=hashlib.sha256(details.encode()).hexdigest(), full_text=details,
        rule='All original metric IDs, anchors, applicability, N/E exclusions and scale values remain unchanged; added text is descriptive guidance only.')
    outputs['skill_rubric_tables_v2.json'] = json.dumps(rubric, ensure_ascii=False, indent=2)+'\n'
    for name, text in outputs.items():
        (HERE/name).write_text(text, encoding='utf-8')
    manifest = dict(version=2, approach='additive v1 extension; same two stages and both original scoring contracts',
                    details_source=str(details_path), generated_files={name:hashlib.sha256(text.encode()).hexdigest() for name,text in outputs.items()},
                    preserved_sources={name:hashlib.sha256(text.encode()).hexdigest() for name,text in originals.items()})
    (HERE/'prompt_manifest_v2.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return outputs


def assert_preserved():
    details=(HERE/'skill_details_v2.txt').read_text()
    for original,generated in (('skill_prompt.txt','skill_prompt_v2.txt'),
                               ('skill_prompt_tables.txt','skill_prompt_tables_v2.txt'),('prompts.txt','prompts_v2.txt')):
        text=(HERE/generated).read_text()
        if (HERE/original).read_text() not in text or details not in text:
            raise ValueError('Missing original requirement or pasted detail in '+generated)
    if (HERE/'skill_prompt_v2.txt').read_text() not in (HERE/'skill_prompt_tables_v2.txt').read_text():
        raise ValueError('Table prompt must include the complete regenerated core skill prompt')
    def compare(old,new,path='rubric'):
        if isinstance(old,dict):
            for key,value in old.items(): compare(value,new[key],path+'.'+key)
        elif isinstance(old,list):
            if len(old)!=len(new): raise ValueError('Changed original list: '+path)
            for i,(a,b) in enumerate(zip(old,new)): compare(a,b,path+f'[{i}]')
        elif old!=new: raise ValueError('Changed original requirement: '+path)
    compare(json.loads((HERE/'skill_rubric_tables.json').read_text()),
            json.loads((HERE/'skill_rubric_tables_v2.json').read_text()))
    return True


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--details',type=Path,default=DEFAULT_DETAILS)
    args=parser.parse_args()
    outputs=generate(args.details)
    assert_preserved()
    print('Generated:', ', '.join(outputs), 'and prompt_manifest_v2.json')
