"""V1-compatible strict validators plus additive V2 qualitative detail."""
import json
import math
from assess_stage_skills import validate_response, validate_table_response

SUMMARY_KEYS=('proficient_behaviors','opportunities_for_improvement','recurring_patterns','coaching_recommendations','limitations')


def validate_v2_response(raw, stage, clip_start, rubric):
    text=raw.strip()
    if text.startswith('```'):
        text=text.split('\n',1)[1].rsplit('```',1)[0].strip()
    value=json.loads(text)
    issues=[]
    # Give all unsupported numeric fields together, without changing model grades.
    for key,rating in value.get('metric_assessments',{}).items():
        if rating.get('score') is not None and not rating.get('evidence_ids'):
            issues.append(f'{key}: numeric score has no evidence_ids; use null/N/E if unsupported')
    if 'base_skill_assessment' not in value:
        issues.append('Missing base_skill_assessment: include the original four-score JSON object')
    for key in ('task_identification','behavioral_observations','detailed_summary'):
        if key not in value: issues.append('Missing '+key)
    if issues: raise ValueError('; '.join(issues))
    result=validate_table_response(raw,stage,clip_start,rubric)
    base=value['base_skill_assessment']
    if base['status']!=value['status']:
        raise ValueError('Original table and base skill statuses must agree')
    result['base_skill_assessment']=validate_response(json.dumps(base),stage,clip_start)
    # Keep table overall_score=None, as in V1; the original four-score mean stays namespaced.
    task=value['task_identification']
    for key in ('task','observed_stage','objective'):
        if not isinstance(task[key],str) or not task[key].strip():
            raise ValueError('Task identification needs '+key)
    observations=value['behavioral_observations']
    if not isinstance(observations,list) or len(observations)>3 or (value['status']=='scorable' and not observations):
        raise ValueError('Provide 1-3 supported behavioral observations for scorable stages')
    for observation in observations:
        a,b=observation['start_seconds'],observation['end_seconds']
        if any(type(t) not in (int,float) or not math.isfinite(t) for t in (a,b)):
            raise ValueError('Behavioral timestamps must be finite numbers')
        a,b=a+clip_start,b+clip_start
        if not stage['start_seconds']-.03<=a<=b<=stage['end_seconds']+.03:
            raise ValueError('Behavioral observation lies outside the target stage')
        for key in ('task_phase','observation','interpretation'):
            if not isinstance(observation[key],str) or not observation[key].strip():
                raise ValueError('Behavioral observation missing '+key)
        if observation['skill_dimension'] not in tuple('ABCDEFGH'):
            raise ValueError('Behavioral skill_dimension must be A-H')
        if observation['valence'] not in ('proficient','less_proficient','neutral','ambiguous'):
            raise ValueError('Invalid behavioral valence')
        if observation['confidence'] not in ('high','medium','low'):
            raise ValueError('Invalid observation confidence')
        refs=observation['evidence_ids']
        if not isinstance(refs,list) or not refs or any(type(i) is not int or not 0<=i<len(value['evidence']) for i in refs):
            raise ValueError('Behavioral observations require valid references to the original evidence')
        observation['start_seconds'],observation['end_seconds']=round(a,3),round(b,3)
    summary=value['detailed_summary']
    missing=[key for key in SUMMARY_KEYS if not isinstance(summary.get(key),str) or not summary[key].strip()]
    if missing:
        raise ValueError('detailed_summary has empty/missing fields: '+', '.join(missing)
            + '. Every summary field must contain nonempty text, including for stage_mismatch and insufficient_evidence. '
              'For an unsupported section, write "Not evaluable because the predicted stage is not visible" or '
              '"None established from this clip", as appropriate. Keep all five summary keys, do not invent behavior, and keep all unsupported scores null.')
    result.update(task_identification=task,behavioral_observations=observations,detailed_summary=summary)
    return result
