"""CPU checks for stage parsing and assessment validation (no model weights)."""
import copy
import json
from pathlib import Path
import unittest

from assess_stage_skills import stages_from_answer, validate_response, validate_table_response


class StageAssessmentTests(unittest.TestCase):
    def setUp(self):
        self.stage = dict(start_seconds=10, end_seconds=13)
        self.response = dict(status='scorable', scores=dict(accuracy=3, economy=2, stability=4, completion_quality=3),
                             evidence=[dict(start_seconds=1.5, end_seconds=2.5, observation='Tool reverses before grasping.')],
                             summary='Repeated alignment correction.', feedback='Align before approaching.', limitations='none')

    def test_real_first_pass_clock_timestamps(self):
        answer = (Path(__file__).parent / 'results/pro32b_timeline_10fps/raw_response.txt').read_text()
        stages = stages_from_answer(answer, 97.626)
        self.assertEqual(len(stages), 24)
        self.assertEqual(stages[-1]['end_seconds'], 97)
        self.assertEqual(stages[-1]['stage'], 'transfer-ring')
        self.assertEqual(stages[-1]['action_id'], 'maneuver-12/action-02')

    def test_timestamp_conversion_and_mean(self):
        value = validate_response(json.dumps(self.response), self.stage, 9)
        self.assertEqual(value['evidence'][0]['start_seconds'], 10.5)
        self.assertEqual(value['overall_score'], 3)

    def test_invalid_evidence_or_scores_are_rejected(self):
        for change in ('outside_interval', 'boolean_score', 'mismatch_with_score', 'no_evidence', 'empty_scores'):
            with self.subTest(change=change):
                value = copy.deepcopy(self.response)
                if change == 'outside_interval':
                    value['evidence'][0]['start_seconds'] = 0
                elif change == 'boolean_score':
                    value['scores']['accuracy'] = True
                elif change == 'mismatch_with_score':
                    value['status'] = 'stage_mismatch'
                elif change == 'no_evidence':
                    value['evidence'] = []
                else:
                    value['scores'] = dict.fromkeys(value['scores'])
                with self.assertRaises(ValueError):
                    validate_response(json.dumps(value), self.stage, 9)

    def test_partial_and_mismatch_have_no_overall_score(self):
        self.response['scores']['accuracy'] = None
        self.assertIsNone(validate_response(json.dumps(self.response), self.stage, 9)['overall_score'])
        self.response['status'] = 'stage_mismatch'
        self.response['scores'] = dict.fromkeys(self.response['scores'])
        self.response['evidence'] = []
        self.assertIsNone(validate_response(json.dumps(self.response), self.stage, 9)['overall_score'])


class SuppliedTableTests(unittest.TestCase):
    def setUp(self):
        self.rubric = json.loads((Path(__file__).parent / 'skill_rubric_tables.json').read_text())
        self.active = [m['id'] for g in self.rubric['groups'] for m in g['metrics'] if 'not_evaluable_reason' not in m]
        self.value = dict(status='scorable', metric_assessments={
            key: dict(score=3, reason='Visible correction before securing ring.', evidence_ids=[0]) for key in self.active},
            evidence=[dict(start_seconds=1.2, end_seconds=2, observation='Tool reverses then approaches ring again.')],
            summary='Repeated correction.', feedback='Improve initial alignment.', limitations='Camera control not demonstrated.')
        self.stage = dict(start_seconds=10, end_seconds=13)

    def test_all_twelve_metrics_and_scope_exclusions(self):
        result = validate_table_response(json.dumps(self.value), self.stage, 9, self.rubric)
        self.assertEqual(len(result['scores']), 12)
        self.assertIsNone(result['overall_score'])
        self.assertEqual(result['evidence'][0]['start_seconds'], 10.2)
        self.assertEqual(result['scores']['depth_perception'], 3)
        for key in ('force_sensitivity', 'respect_for_tissue', 'knowledge_of_instruments',
                    'use_of_assistants', 'knowledge_of_specific_procedure'):
            self.assertIsNone(result['scores'][key])
            self.assertEqual(result['metric_assessments'][key]['origin'], 'scope_policy')

    def test_bad_evidence_reference_and_missing_criterion(self):
        for change in ('bad_reference', 'missing_criterion', 'null_with_evidence', 'missing_reason'):
            with self.subTest(change=change):
                value = copy.deepcopy(self.value)
                rating = value['metric_assessments']['depth_perception']
                if change == 'bad_reference':
                    rating['evidence_ids'] = [5]
                elif change == 'missing_criterion':
                    del value['metric_assessments']['efficiency']
                elif change == 'null_with_evidence':
                    rating['score'] = None
                else:
                    rating['reason'] = ''
                with self.assertRaises(ValueError):
                    validate_table_response(json.dumps(value), self.stage, 9, self.rubric)


if __name__ == '__main__':
    unittest.main()
