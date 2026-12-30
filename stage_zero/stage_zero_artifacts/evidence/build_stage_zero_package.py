from pathlib import Path
from collections import defaultdict
from urllib.parse import urlsplit
import csv, json, hashlib, shutil

src = Path('/Users/dheeraj/Major project/Project stages/stage_zero')
out = Path('/Users/dheeraj/Major project/documentation/Slope_collapse_detection/stage_zero_artifacts')
base = src / 'outputs'
joint = base / 'joint_checks'

def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()

def readcsv(p, delimiter=','):
    with p.open(newline='', encoding='utf-8') as f:
        r = csv.DictReader(f, delimiter=delimiter)
        return list(r)

def writecsv(p, rows, delimiter=',', fields=None):
    with p.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]), delimiter=delimiter)
        w.writeheader()
        w.writerows(rows)

if out.exists():
    raise SystemExit('Destination exists; refusing to overwrite.')
blocks = readcsv(joint/'consolidated/blocks_summary.csv')
if len(blocks) != 18 or len({(b['partition'], b['start_utc']) for b in blocks}) != 18:
    raise SystemExit('Unexpected block list')
manifest = readcsv(base/'manifest.tsv', '\t')
fields = list(manifest[0])
daily, gaps, files = [], [], []
checked = {}
for b in blocks:
    part, start = b['partition'], b['start_utc']
    block = f'{part}_{start.replace("-", "")}'
    folder = joint / block
    provenance = json.loads((folder/'provenance.json').read_text())
    days = readcsv(folder/'joint_coverage.csv')
    gs = readcsv(folder/'joint_gaps.csv')
    if len(days) != 14:
        raise SystemExit(f'Unexpected daily rows: {block}')
    daily.extend(dict(block_id=block, **r) for r in days)
    gaps.extend(dict(block_id=block, partition=part, **r) for r in gs)
    logs = {}
    for item in provenance['sources']:
        p = Path(item['path'])
        p.relative_to(src)
        if not p.is_file():
            raise SystemExit(f'Missing source: {p}')
        if p not in checked:
            checked[p] = digest(p)
        if checked[p] != item['sha256']:
            raise SystemExit(f'Hash mismatch: {p}')
        logpath = p.parent/'checks.jsonl'
        if logpath not in logs:
            logs[logpath] = [json.loads(line) for line in logpath.read_text().splitlines() if line.strip()]
        matches = [r for r in logs[logpath] if Path(r['file']).name == p.name]
        if not matches and block == 'calibration_20200706' and p.name == 'kkn_20200706.mseed':
            log = dict(date='2020-07-06', url='', http_status='unknown')
        elif len(matches) == 1 and matches[0]['sha256'] == checked[p]:
            log = matches[0]
        else:
            raise SystemExit(f'Log mismatch: {p}')
        url = urlsplit(log['url'])
        files.append(dict(block_id=block, partition=part, date_utc=log['date'],
                          local_path=str(p.relative_to(src)), sha256=checked[p],
                          bytes=p.stat().st_size, request_url=log['url'],
                          log_path=str(logpath.relative_to(src)) if matches else 'unavailable'))
        manifest.append(dict(id=f"{block}:{log['date']}",
            start_utc=log['date']+'T00:00:00Z' if matches else '',
            end_utc=__import__('datetime').datetime.fromisoformat(log['date']).replace(
                tzinfo=__import__('datetime').timezone.utc).__add__(
                __import__('datetime').timedelta(days=1)).strftime('%Y-%m-%dT%H:%M:%SZ') if matches else '',
            network='NK',station='KKN',location='',channels='BH?',
            source_url=f'{url.scheme}://{url.netloc}{url.path}' if matches else '',query=url.query,
            query_basis='saved daily request log' if matches else 'saved file; request log unavailable',retrieved_utc='unknown',
            run_started_utc='unknown',http_status=log['http_status'],
            bytes=p.stat().st_size,local_path=str(p.relative_to(src)),
            sha256=checked[p],error=''))
for r in json.loads((base/'responses.json').read_text()):
    p = src/r['source_path']
    if p not in checked:
        checked[p] = digest(p)
    if checked[p] != r['source_sha256']:
        raise SystemExit(f'XML hash mismatch: {p}')

out.mkdir(parents=True)
e = out/'evidence'
e.mkdir()
for name in ('coverage.csv','gaps.csv','responses.json','sources.tsv',
             'response_epoch_checks.csv','response_function_comparison.csv'):
    shutil.copy2(base/name, out/name)
shutil.copy2(base/'manifest.tsv',e/'original_probe_and_metadata_manifest.tsv')
for name in ('blocks_summary.csv','partition_summary.csv'):
    shutil.copy2(joint/'consolidated'/name,out/name)
for b in blocks:
    block = f"{b['partition']}_{b['start_utc'].replace('-', '')}"
    dest = e/'joint_provenance'
    dest.mkdir(exist_ok=True)
    shutil.copy2(joint/block/'provenance.json',dest/(block+'.json'))
writecsv(out/'manifest.tsv',manifest,'\t',fields)
writecsv(out/'waveform_manifest.tsv',files,'\t')
writecsv(out/'joint_coverage.csv',daily)
writecsv(out/'joint_gaps.csv',gaps,fields=['block_id','partition','start_utc','end_utc_exclusive','duration_s'])

(out/'data_facts.md').write_text("""# Stage 0 data facts

## Decision status

Scoped prototype feasibility is supported by the saved evidence. Gate 0 remains open. No future performance or data availability is guaranteed. The owner must approve any revised scope and gate.

## Station and response

NK.KKN, location blank, BHE/BHN/BHZ, 50 Hz. Both saved StationXML files describe one open-ended epoch per channel starting 2016-05-22 UTC, 15 stages, m/s to counts, sensitivity 636672000 at 0.05 Hz. The 54 block-channel coverage checks passed. Sampled response functions agree to floating-point precision over 200 frequencies from 0.5–15 Hz within each channel. Physical stability and waveform deconvolution remain untested.

## Evaluation exposure

Nine provisional 14-day calibration blocks and nine report-only blocks. Each partition has 10886400 s nominal. Calibration has 10886132.96 s joint header coverage and 267.04 s missing. Report-only has 10881869.98 s joint header coverage and 4530.02 s missing. See the daily and gap tables for detail. Header availability does not establish signal quality or label suitability. Strict daily passes (106/126 and 104/126) are a different metric.

## 2026 gate limitation

The coverage tables document three 60 s probes per channel in [2026-01-13, 2026-08-26) UTC. The remainder is unknown, not a measured gap. Gate 0 as written requires all gaps longer than 1 h in the stated period, response epochs, reconciliation with the proposed census and an encoded embargo. This package does not establish the complete census or embargo assertion.

## Target and limits

USGS us7000tbwb and Adhikari et al. (2026) report different origin estimates, 02:52:10 and 02:52:16 UTC on 2026-08-26, and different source coordinates. Owner reported a USGS-based distance of 57.12 km. Reference origin and coordinates require resolution. Prior target timestamp/gap checks and a 2024-02-15 check are recorded. Target is not untouched. No detector performance or SC/EQ/NO discrimination has been established.

## Constraints

Approximately 8 weeks at 15–20 h/week. Source suitability, labels and licences require review. Keep the report-only partition out of tuning. The main event should be accessed for frozen replay under the approved exposure policy.
""")
scope = ['# Evaluation scope', '', 'Working allocation only. Exact dates, methods, exposure criteria and closure require owner approval.', '', '## Candidate blocks', '', '| Role | Start UTC inclusive | End UTC exclusive |', '|---|---|---|']
for b in blocks:
    scope.append(f"| {b['partition']} | {b['start_utc']} | {b['end_utc_exclusive']} |")
scope += ['', '## Protections', '',
          '- Calibration may inform settings only after scope approval. Report-only blocks remain sealed for scoring.',
          '- Use simultaneous three-channel exposure with explicit gaps. Header availability is provisional until signal-quality and boundary rules are approved.',
          '- Exclude the proposed 38-day embargo beginning 2026-07-20 and the target from training and tuning. Exact endpoints and assertions require verification.',
          '- Prior exploratory and rejected candidates are not untouched holdouts. Preserve their logs and selection history.',
          '- Prior target timestamp/gap checks occurred on 2026-08-26; 2024-02-15 was also inspected. Record exposure before final evaluation.',
          '- Fetch and evaluate the main event only under the approved frozen replay procedure after Gate 4. Earlier availability does not guarantee future access.',
          '- Full 2026 census, response-removal stability, signal quality and final source suitability remain open.']
(out/'evaluation_scope.md').write_text('\n'.join(scope)+'\n')
(out/'README.md').write_text(f"""# Stage 0 artifact package

Status: provisional, Gate 0 open. No raw files were moved or deleted.

Original evidence root: {src}

All local_path and log_path fields in manifests are relative to that root. The original probe manifest is preserved in evidence/. The combined manifest includes historical probes and selected daily requests; it is not a continuous archive census. Historical probe hashes were copied, not rechecked. Selected waveform and XML hashes were checked against saved records while building this package. Hash checks do not validate waveform quality.

coverage.csv and gaps.csv retain the original probe-level evidence. joint_coverage.csv and joint_gaps.csv contain selected-block header-based results. blocks_summary.csv and partition_summary.csv consolidate those results. Joint provenance and original request manifest are in evidence/. The raw MiniSEED, StationXML, logs and scripts remain in the original root.

Response checks compare metadata and sampled functions, not physical instrument stability. Source candidates and dates remain provisional. No target waveforms were decoded or fetched during package assembly.
""")
print('Created:', out)
print('Blocks:',len(blocks),'daily rows:',len(daily),'joint gap rows:',len(gaps))
print('Selected waveform references:',len(files),'unique verified source hashes:',len(checked))
