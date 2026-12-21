"""Decoder ancestry shared by calibration, mining, evaluation and checkpoint selection."""
from pathlib import Path

from .prompt_loader import prompt_hash
from .stage_context import require
from .timeline import HERE, read_json, write_json

# Pin parsed values too, so an edited file in configs/ cannot become a new fixed policy.
FIXED = {
    'p4_baseline.yaml': '45da2b006e53dc2605224ea15e2713a6ed5db769b93b31da2c451972fbba5878',
    'p4_decoder.yaml': '9ada555b61b4a12de5ba7d98acd5bb8d6f5a66dee3dbfad2a88b04b91f1e3c85',
}


def calibration_step(meta, parents):
    return dict(mode='exploratory' if meta['exploratory'] else 'oof', split=meta['split'],
                oof=meta['oof'], manifest_sha256=meta['manifest_sha256'],
                decoder_hash=meta['decoder_hash'], parents_hash=prompt_hash(parents),
                sources_hash=prompt_hash(meta['sources']), grid_hash=prompt_hash(meta['grid']))


def decoder_lineage(path, decoder):
    """Never infer eligibility from a calibrated file's values alone."""
    path = Path(path).resolve()
    value = prompt_hash(decoder)
    if path.parent == (HERE/'configs').resolve() and FIXED.get(path.name) == value:
        return [dict(mode='fixed', name=path.name, decoder_hash=value)]
    cal = path.parent/'calibration_metadata.json'
    sidecar = path.parent/'decoder_provenance.json'
    if cal.is_file():
        meta = read_json(cal)
        chain = meta.get('decoder_lineage')
        if chain:
            require(chain[-1] == calibration_step(meta, chain[:-1]), 'Inconsistent calibration metadata')
    elif sidecar.is_file():
        chain = read_json(sidecar)['decoder_lineage']
    else:
        chain = None
    if not chain:
        return [dict(mode='exploratory', decoder_hash=value)]
    require(chain[-1]['decoder_hash'] == value, 'Decoder changed since calibration')
    return chain


def lineage_mode(chain, decoder_hash, manifest_sha256):
    if not chain or chain[-1].get('decoder_hash') != decoder_hash:
        return 'exploratory'
    root = chain[0]
    if (root.get('mode') != 'fixed' or root.get('name') not in FIXED
            or FIXED[root['name']] != root.get('decoder_hash')):
        return 'exploratory'
    for i, step in enumerate(chain[1:], 1):
        if (step.get('mode') != 'oof' or step.get('split') != 'train' or step.get('oof') is not True
                or step.get('manifest_sha256') != manifest_sha256
                or step.get('parents_hash') != prompt_hash(chain[:i])
                or not all(step.get(k) for k in ('decoder_hash', 'sources_hash', 'grid_hash'))):
            return 'exploratory'
    return chain[-1]['mode']


def require_formal(chain, decoder_hash, manifest_sha256):
    mode = lineage_mode(chain, decoder_hash, manifest_sha256)
    require(mode in ('fixed', 'oof'), 'Unverified or exploratory decoder ancestry')
    return mode


def save_lineage(directory, chain):
    write_json(directory/'decoder_provenance.json', dict(decoder_lineage=chain))
