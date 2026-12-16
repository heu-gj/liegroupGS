"""Read the severe-degradation rule under its original locked field name."""
import os
from pathlib import Path

import score

original_decision = score.decision


def decision_from_locked_protocol(values, rows, equivariance, protocol):
    rule = protocol['decision']
    assert 'severe_ate_degradation_fraction' not in rule
    return original_decision(values, rows, equivariance, {
        **protocol,
        'decision': {**rule, 'severe_ate_degradation_fraction': rule['severe_ate_degradation']},
    })


if __name__ == '__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    score.torch.set_num_threads(2)
    score.torch.set_num_interop_threads(2)
    score.decision = decision_from_locked_protocol
    score.main()
    score.write_json(score.OUT/'scoring_recovery.json', {
        'reason': 'Original scorer expected severe_ate_degradation_fraction. Alias to the original locked severe_ate_degradation field.',
        'threshold_unchanged': True,
        'pose_optimization_repeated': False,
        'protocol_sha256': score.sha256(score.OUT/'protocol_lock.json'),
        'original_scorer_sha256': score.sha256(Path(score.__file__)),
        'scoring_entrypoint_sha256': score.sha256(Path(__file__)),
        'optimization_lock_sha256': score.sha256(score.OUT/'optimization_lock.json'),
    })
