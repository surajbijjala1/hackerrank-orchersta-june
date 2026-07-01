# Evaluation Report — Multi-Modal Evidence Review

Provider: `anthropic`  |  Model: `claude-sonnet-4-6`  |  Sample rows: 20

## Strategy comparison

### Strategy: two_stage (Strategy B, two-stage pipeline)

- rows: 20

| field | exact-match accuracy |
|---|---|
| claim_status | 80.0% |
| issue_type | 45.0% |
| object_part | 85.0% |
| severity | 70.0% |
| evidence_standard_met | 90.0% |
| valid_image | 95.0% |

- risk_flags precision: 66.2%
- risk_flags recall: 70.0%

claim_status confusion (expected -> predicted):
- contradicted -> contradicted: 2
- contradicted -> not_enough_information: 1  <-- mismatch
- contradicted -> supported: 2  <-- mismatch
- not_enough_information -> not_enough_information: 1
- not_enough_information -> supported: 1  <-- mismatch
- supported -> supported: 13

### Strategy: baseline (Strategy A, single mega-prompt)

- rows: 20

| field | exact-match accuracy |
|---|---|
| claim_status | 80.0% |
| issue_type | 65.0% |
| object_part | 80.0% |
| severity | 75.0% |
| evidence_standard_met | 85.0% |
| valid_image | 95.0% |

- risk_flags precision: 64.1%
- risk_flags recall: 70.4%

claim_status confusion (expected -> predicted):
- contradicted -> contradicted: 2
- contradicted -> not_enough_information: 1  <-- mismatch
- contradicted -> supported: 2  <-- mismatch
- not_enough_information -> not_enough_information: 2
- supported -> contradicted: 1  <-- mismatch
- supported -> supported: 12

**Final strategy chosen for output.csv: `baseline`** (best composite score = 10*claim_status_accuracy + mean_field_accuracy). Tie on claim_status is broken by overall accuracy; the single-call baseline also costs ~half as much.

## Operational analysis

### two_stage

- model: `claude-sonnet-4-6`
- model calls (sample, 20 rows): 40
- images processed (sample): 29
- input tokens (sample): 86,209
- output tokens (sample): 12,563
- sample runtime: 248.3s
- sample cost (assumed pricing): $0.4471
- **projected full test cost** (44 rows, linear scale): $0.9836
- projected test calls: ~88

### baseline

- model: `claude-sonnet-4-6`
- model calls (sample, 20 rows): 20
- images processed (sample): 29
- input tokens (sample): 42,733
- output tokens (sample): 4,685
- sample runtime: 116.9s
- sample cost (assumed pricing): $0.1985
- **projected full test cost** (44 rows, linear scale): $0.4366
- projected test calls: ~44

### Pricing assumptions
- `claude-sonnet-4-6`: $3.0/1M input tokens, $15.0/1M output tokens.

### Rate limit / throttling strategy
- Client-side sliding-window limiter at 14 requests/min (models.py) to stay under provider RPM quotas.
- Exponential backoff with 4 retries on transient errors / 429s (tenacity).
- Two-stage Stage 2 is text-only (no image tokens), reducing cost.
- Predictions are cached to CSV so re-scoring never re-spends tokens.
- Per row: two_stage = 2 calls (1 vision + 1 text); baseline = 1 call.

## Remaining mismatches (primary strategy)

- user_002 (images/sample/case_002/img_1.jpg;images/sample/case_002/img_2.jpg): claim_status: exp='supported' got='contradicted'; severity: exp='low' got='none'; evidence_standard_met: exp='true' got='false'
- user_004 (images/sample/case_003/img_1.jpg;images/sample/case_003/img_2.jpg): issue_type: exp='crack' got='glass_shatter'
- user_005 (images/sample/case_005/img_1.jpg;images/sample/case_005/img_2.jpg): issue_type: exp='scratch' got='dent'; object_part: exp='rear_bumper' got='quarter_panel'; severity: exp='low' got='none'
- user_008 (images/sample/case_008/img_1.jpg): object_part: exp='front_bumper' got='hood'; evidence_standard_met: exp='true' got='false'
- user_009 (images/sample/case_009/img_1.jpg): issue_type: exp='crack' got='glass_shatter'
- user_011 (images/sample/case_011/img_1.jpg): issue_type: exp='stain' got='water_damage'
- user_018 (images/sample/case_013/img_1.jpg): issue_type: exp='crack' got='glass_shatter'
- user_020 (images/sample/case_014/img_1.jpg): claim_status: exp='contradicted' got='supported'; issue_type: exp='none' got='dent'; object_part: exp='trackpad' got='base'; severity: exp='none' got='low'
- user_030 (images/sample/case_016/img_1.jpg;images/sample/case_016/img_2.jpg): object_part: exp='seal' got='package_side'
- user_033 (images/sample/case_019/img_1.jpg): claim_status: exp='contradicted' got='not_enough_information'; severity: exp='low' got='unknown'; evidence_standard_met: exp='true' got='false'
- user_034 (images/sample/case_020/img_1.jpg;images/sample/case_020/img_2.jpg): claim_status: exp='contradicted' got='supported'; issue_type: exp='none' got='torn_packaging'; severity: exp='none' got='medium'; valid_image: exp='true' got='false'
