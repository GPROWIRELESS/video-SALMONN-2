import copy
import json
from pathlib import Path
import unittest
from generate_prompts_v2 import assert_preserved
from skill_contract_v2 import validate_v2_response,SUMMARY_KEYS


class V2CompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.rubric=json.loads((Path(__file__).parent/'skill_rubric_tables_v2.json').read_text())
        active=[m['id'] for g in self.rubric['groups'] for m in g['metrics'] if 'not_evaluable_reason' not in m]
        ev=[dict(start_seconds=1.2,end_seconds=1.8,observation='Instrument makes a small alignment correction.')]
        self.value=dict(status='scorable',metric_assessments={k:dict(score=3,reason='Small alignment correction.',evidence_ids=[0]) for k in active},
                        evidence=ev,summary='Controlled movement with adjustment.',feedback='Align before approaching.',limitations='Short stage interval.',
                        base_skill_assessment=dict(status='scorable',scores=dict(accuracy=3,economy=3,stability=3,completion_quality=3),evidence=copy.deepcopy(ev),summary='Controlled adjustment.',feedback='Improve initial alignment.',limitations='Short interval.'),
                        task_identification=dict(task='ring transfer',observed_stage='reach-ring',objective='secure grasp'),
                        behavioral_observations=[dict(start_seconds=1.2,end_seconds=1.8,task_phase='grasp acquisition',observation='Instrument adjusts before grasp.',skill_dimension='A',interpretation='Correction improves alignment.',valence='neutral',confidence='medium',evidence_ids=[0])],
                        detailed_summary={k:'Limited evidence in this interval.' for k in SUMMARY_KEYS})
        self.stage=dict(start_seconds=10,end_seconds=13)

    def test_every_original_requirement_and_pasted_detail_preserved(self):
        self.assertTrue(assert_preserved())

    def test_original_formats_and_local_time_conversion(self):
        result=validate_v2_response(json.dumps(self.value),self.stage,9,self.rubric)
        self.assertEqual(len(result['scores']),12)
        self.assertEqual(set(result['base_skill_assessment']['scores']),{'accuracy','economy','stability','completion_quality'})
        self.assertIsNone(result['overall_score'])
        self.assertEqual(result['base_skill_assessment']['overall_score'],3)
        self.assertEqual(result['evidence'][0]['start_seconds'],10.2)
        self.assertEqual(result['behavioral_observations'][0]['start_seconds'],10.2)
        self.assertEqual(result['base_skill_assessment']['evidence'][0]['start_seconds'],10.2)
        for key in ('force_sensitivity','respect_for_tissue','knowledge_of_instruments','use_of_assistants','knowledge_of_specific_procedure'):
            self.assertIsNone(result['scores'][key])

    def test_unsupported_numeric_grades_are_rejected_not_replaced(self):
        value=copy.deepcopy(self.value)
        value['metric_assessments']['bimanual_dexterity']['evidence_ids']=[]
        with self.assertRaisesRegex(ValueError,'bimanual_dexterity'):
            validate_v2_response(json.dumps(value),self.stage,9,self.rubric)
        self.assertEqual(value['metric_assessments']['bimanual_dexterity']['score'],3)

    def test_additions_cannot_relax_original_evidence_or_status_rules(self):
        for mode in ('too_many_evidence','outside_target','base_status_mismatch','invalid_confidence'):
            value=copy.deepcopy(self.value)
            if mode=='too_many_evidence': value['evidence']*=4
            elif mode=='outside_target': value['behavioral_observations'][0]['start_seconds']=0
            elif mode=='base_status_mismatch': value['base_skill_assessment']['status']='insufficient_evidence'
            else: value['behavioral_observations'][0]['confidence']='certain'
            with self.subTest(mode=mode),self.assertRaises(ValueError):
                validate_v2_response(json.dumps(value),self.stage,9,self.rubric)

    def test_mismatch_keeps_scores_null_and_requires_explicit_ne_summaries(self):
        value=copy.deepcopy(self.value)
        value['status']='stage_mismatch'
        value['evidence']=[]
        value['behavioral_observations']=[]
        for rating in value['metric_assessments'].values():
            rating.update(score=None,evidence_ids=[],reason='Predicted stage not visible.')
        value['base_skill_assessment'].update(status='stage_mismatch',evidence=[],scores=dict.fromkeys(value['base_skill_assessment']['scores']))
        value['detailed_summary']=dict.fromkeys(SUMMARY_KEYS,'')
        with self.assertRaisesRegex(ValueError,'including for stage_mismatch'):
            validate_v2_response(json.dumps(value),self.stage,9,self.rubric)
        value['detailed_summary']=dict.fromkeys(SUMMARY_KEYS,'Not evaluable because the predicted stage is not visible.')
        result=validate_v2_response(json.dumps(value),self.stage,9,self.rubric)
        self.assertTrue(all(v is None for v in result['scores'].values()))
        self.assertTrue(all(v is None for v in result['base_skill_assessment']['scores'].values()))


if __name__=='__main__': unittest.main()
