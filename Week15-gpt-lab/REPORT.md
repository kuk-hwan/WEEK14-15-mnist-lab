# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

> 작성 현황: Day 1~8 구현과 Smoke·Light·Basic 실행 결과를 작성했습니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| 301 | 12팀 | 국환, 김명준 | 각자 branch(`feat/gpt/kmj`)에서 구현하고 Pull Request로 `main`에 병합 |

---

## 1. 전체 흐름

text -> token -> Dataset -> attention -> GPT -> loss·classification이 어떻게 연결되는지 설명합니다.
대표 tensor 상태는 `python tools/selfcheck.py --day 7 --trace`로 확인할 수 있습니다.

```text
text
-> UTF-8 bytes / BPE token IDs
-> next-token Dataset (input, target)        (B, T) / (B, T)
-> tok_emb + pos_emb                         (B, T, C)
-> causal multi-head self-attention          (B, H, T, T) -> (B, T, C)
-> TransformerBlock x N                      (B, T, C)
-> final_norm -> out_head                    (B, T, V)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치 logits (B, 2)
```

설명:

- **토큰화:** 모델은 숫자로만 계산하므로 문자열을 UTF-8 byte(+4)로 바꾸고, 자주 붙어 나오는 쌍을 합친 BPE token ID로 변환합니다. byte 단위라 `<unk>` 없이 한글·영문·이모지를 모두 표현합니다.
- **Dataset:** 긴 token 목록을 길이 `max_length`의 윈도로 잘라 `input`과, 한 칸 뒤로 민 `target`을 만듭니다. 윈도 하나에 위치마다 하나씩, 총 `T`개의 "다음 token 맞히기" 문제가 들어 있습니다. 정답이 텍스트 자체에 있어 레이블이 필요 없습니다(자기 지도 학습).
- **Embedding:** token ID는 번호표일 뿐이라 의미의 크기를 가지지 않으므로 `nn.Embedding`으로 벡터로 바꿉니다. 같은 token도 위치가 다르면 달라지도록 position embedding을 더합니다. `(B, T, C) + (T, C)`는 broadcasting으로 더합니다.
- **Attention:** 각 token이 다른 token과의 관련도(Q·K 내적)를 계산하고, 그 비율로 V를 가중합해 문맥이 반영된 새 벡터를 만듭니다. GPT는 미래 token을 보면 정답을 미리 보는 꼴이 되므로 미래 위치를 `-inf`로 가려(causal mask) softmax 뒤 weight가 0이 되게 합니다.
- **GPT와 loss·생성:** TransformerBlock을 쌓고 `final_norm`과 `out_head`를 거쳐 vocabulary 전체에 대한 logits `(B, T, V)`를 만듭니다. 학습에서는 `B*T`개 위치의 next-token cross entropy 평균을 loss로 쓰고, 생성에서는 마지막 위치의 logits에서 token 하나를 골라 입력 뒤에 붙이기를 반복합니다.
- **분류:** 다음 token 예측으로 사전 학습한 backbone을 재사용합니다. `out_head`를 `Linear(C, 2)`로 교체해 `(B, T, 2)`를 만들고, 문장 전체를 본 마지막 non-pad 위치를 골라 `(B, 2)` logits와 감성 레이블로 cross entropy를 계산합니다.

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

- **쌍 세기:** 한 칸씩 밀며 이웃한 쌍을 셉니다. `[5, 5, 5]`는 겹치는 위치도 각각 세므로 `(5, 5)`가 2회입니다. 길이가 0이나 1이면 `{}`입니다.
- **병합:** 왼쪽부터 훑으며 일치하면 새 ID를 넣고 2칸, 아니면 1칸 이동합니다. 그래서 `[5, 5, 5]`는 `[99, 99]`가 아니라 `[99, 5]`입니다. `[99, 99]`로 풀면 원문 5가 4개가 되어 길이가 달라집니다.
- **쌍 선택:** 빈도는 최대, 동률이면 ID는 최소여야 합니다. 방향이 반대라서 `key=(빈도, -앞 ID, -뒤 ID)`로 한 번의 `max`에 담았습니다. 이 규칙이 제공 vocabulary와 같은 결과를 냅니다.
- **종료와 등록:** 새 token을 등록하기 전에 쌍이 없거나 최대 빈도가 2 미만이면 멈춥니다. 새 ID는 `len(id_to_token)`(260부터 1씩 증가)이고, 새 token의 bytes는 두 token의 bytes를 이어 붙인 값입니다. `id_to_token`, `token_to_id`, `merges` 세 곳을 모두 갱신하며, `encode`가 `merges`의 순서대로 다시 적용하므로 순서가 곧 ID입니다.
- **encode·decode (제공 코드):** decode는 저장된 bytes를 이어 붙인 뒤 마지막에 한 번만 `decode("utf-8")`를 호출합니다. 한글은 3 byte라 byte마다 문자로 바꾸면 중간에서 깨집니다.

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

- **윈도:** `range(0, len(token_ids) - max_length, stride)`로 시작 위치를 정합니다. target의 마지막 칸 `i + max_length`가 리스트 안에 있어야 하므로 끝 값이 `len - max_length`입니다. token이 `max_length`개뿐이면 target을 만들 수 없어 샘플이 0개입니다.
- **stride:** `stride = max_length`이면 겹침이 없고, 작을수록 샘플이 늘지만 같은 텍스트를 여러 번 봅니다. token 33개, `max_length = 8`, `stride = 8`이면 시작 0, 8, 16, 24에서 4개가 나오며 마지막 target이 마지막 token(32)입니다.
- **Embedding (제공 코드):** `tok_emb(vocab_size, C)`와 `pos_emb(context_length, C)`는 `GPTModel.__init__`에서 만들어지고 `forward`에서 더합니다(Day 7 구현). `pos_emb`의 행 수가 모델이 한 번에 읽을 수 있는 최대 길이입니다.

### 2.3 Attention (single-head, causal multi-head)

- **single-head (`scaled_dot_product_attention`):** `queries @ keys^T` → mask 칸을 `-inf` → `sqrt(D)`로 나눈 softmax(마지막 축) → `values` 가중합 순서입니다.
- **`-inf`를 쓰는 이유:** 가릴 칸에 0을 넣으면 `exp(0) = 1`이라 오히려 큰 weight를 받습니다(점수 -2와 비교하면 `[12%, 88%]`). `-inf`는 `exp(-inf) = 0`이라 정확히 0이 됩니다.
- **`sqrt(D)`로 나누는 이유:** 내적은 D개를 더하므로 D가 클수록 값이 커지고, softmax가 한쪽으로 쏠려(`[10, 20]`은 `[0.005%, 99.995%]`) 학습이 거의 진행되지 않습니다.
- **dropout:** 가중합에 쓰는 weight에만 적용하고, 반환하는 `attn_weights`는 dropout 전 값(행 합 1)을 유지합니다.
- **Day 5 재사용:** 마지막 두 축(T, D)만 사용하도록 `transpose(-2, -1)`를 썼습니다. 앞쪽 차원은 `(B)`든 `(B, H)`든 상관없이 동작합니다.
- **causal multi-head (`MultiHeadAttention.forward`):** `W_query`·`W_key`·`W_value`로 `(B, T, d_out)`의 Q, K, V를 만들고 → head 분리 `(B, H, T, D)` → Day 4 함수 호출 → head 결합 `(B, T, d_out)` → `out_proj` 순서입니다. `d_out = H * D`입니다.
- **head 분리 순서:** `(B, T, d_out)`을 곧바로 `(B, H, T, D)`로 `view`하면 shape는 같지만 서로 다른 token의 feature가 한 head에 섞입니다. 마지막 축을 `(H, D)`로 나눠 `(B, T, H, D)`로 만든 뒤 `transpose(1, 2)`로 head 축을 앞으로 옮깁니다. 같은 입력에서 두 방식의 값이 다름을 확인했습니다.
- **head 결합:** `transpose` 뒤에는 memory가 연속적이지 않아 `view`가 실패하므로 `contiguous()`를 먼저 호출합니다. 합치는 크기는 `d_in`이 아니라 `d_out`입니다.
- **causal mask:** `self.mask`는 `context_length` 크기이므로 입력 길이 `T`만큼 `[:T, :T]`로 잘라 `bool`로 바꿉니다. `(T, T)` mask가 모든 batch와 head에 똑같이 broadcast됩니다. 대각선(자기 자신)은 가리지 않습니다.
- **`out_proj`와 dropout:** head별로 따로 찾은 정보를 `out_proj`가 서로 조합합니다. attention dropout은 `self.dropout`을 Day 4 함수에 넘겨 적용합니다.

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

- **LayerNorm:** `out = scale * (x - mean) / sqrt(var + eps) + shift`입니다. batch나 다른 token이 아니라 **마지막 차원(각 token 자기 벡터)**만 보고 `dim=-1, keepdim=True`로 평균·분산을 구합니다. 분산은 `unbiased=False`(편향 분산)로 `nn.LayerNorm`과 같고, `eps`는 모든 값이 같아 분산이 0일 때 0으로 나누는 것을 막습니다. `scale`(초기 1)과 `shift`(초기 0)는 정규화 뒤 크기와 기준점을 다시 조절하는 학습 파라미터입니다.
- **FeedForward:** `Linear(C, 4C) → GELU → Linear(4C, C)`입니다. token마다 독립적으로 확장하고 비선형 변환한 뒤 원래 크기로 줄여, 입출력 크기가 같아야 블록을 쌓고 shortcut을 더할 수 있습니다. 활성화 함수가 없으면 두 Linear가 하나의 선형 변환(`6x - 2` 꼴)이 됩니다.
- **TransformerBlock:** pre-LN + shortcut입니다. 각 경로에 들어가기 직전의 `x`를 보관(`shortcut`)하고, `norm → sublayer → drop_shortcut`을 거친 결과에 더합니다. 경로는 attention(`norm1 → att`)과 FeedForward(`norm2 → ff`) 두 개이고, 두 번째 경로의 shortcut은 첫 경로의 결과입니다.
- **GPTModel.forward:** `tok_emb(in_idx)` `(B, T, C)`에 `pos_emb(0..T-1)` `(T, C)`를 broadcasting으로 더하고 `drop_emb → trf_blocks → final_norm → out_head` 순서로 `(B, T, V)`를 만듭니다. 위치 인덱스는 입력과 같은 device에 만듭니다(GPU에서 확인). 반환값은 확률이 아니라 softmax 전 logits입니다.
- **calc_loss_batch:** `F.cross_entropy`는 `(N, V)`와 `(N,)`을 받으므로 `logits.flatten(0, 1)`과 `target.flatten()`으로 `(B*T, V)`, `(B*T,)`로 펼칩니다. 같은 순서로 펼쳐야 위치와 정답의 짝이 유지됩니다. softmax는 함수 안에서 적용되므로 미리 적용하지 않습니다.
- **generate_text_simple:** 뒤쪽 `context_size`개만 모델에 넣고(`pos_emb` 범위 초과 방지), 마지막 위치 logits의 argmax를 `(B, 1)`로 골라 **자르기 전의 전체 `idx`** 뒤에 붙입니다. gradient가 필요 없어 `torch.no_grad()`로 감쌉니다.
- **학습 루프 (제공 코드):** `optimizer.zero_grad() → calc_loss_batch → loss.backward() → optimizer.step()` 순서이고, `evaluate_model`은 `model.eval()`과 `torch.no_grad()`로 평가한 뒤 `model.train()`으로 돌아갑니다.

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

- **동결과 교체:** 모든 parameter를 `requires_grad=False`로 동결한 뒤 `out_head`를 `Linear(emb_dim, 2)`로 교체합니다. `emb_dim`은 기존 `out_head.in_features`에서 얻고, 모델이 GPU에 있어도 되도록 같은 device에 둡니다.
- **일부만 학습:** 새 `out_head`, 마지막 TransformerBlock, `final_norm`만 학습합니다. 사전 학습한 앞쪽 표현은 유지하고 출력에 가까운 부분만 분류에 맞춥니다.
- **마지막 non-pad 위치:** causal이라 위치 `i`는 `0..i`만 보므로 문장 전체를 본 위치는 마지막 유효 token입니다. padding은 오른쪽에 붙으므로 `(non-pad 개수 - 1).clamp(min=0)`으로 샘플마다 위치를 정합니다. 모두 pad인 샘플은 위치 0입니다.
- **`[:, -1, :]`를 쓰지 않는 이유:** pad 위치의 출력을 읽게 되어 같은 문장도 padding 길이에 따라 결과가 달라집니다. 노트북에서 마지막 non-pad 방식은 padding 길이가 달라도 같고(`True`), `[:, -1, :]`는 달라짐(`False`)을 확인했습니다.
- **두 loss의 차이:** 사전 학습 loss는 모든 위치에서 다음 token(V개 중 하나)을, 분류 loss는 문장당 한 위치에서 감성(2개 중 하나)을 맞힙니다. 이름이 같은 `calc_loss_batch`지만 `train.py`와 `finetune.py`의 함수는 다릅니다.

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`): **84개 전부 통과**(BPE 17, Dataset 6, single-head attention 10, multi-head attention 12, model 21, train 7, finetune 11). `gpt-lab.ipynb`의 코드 셀 44개를 순서대로 실행해 오류가 없음을 확인(`RUN_BASIC = False`).
- 초기 loss와 `ln(vocab_size)` 비교: **5.777** vs `ln(300)` = **5.704** (Smoke 설정, 무작위 token `(4, 16)`). `-log_softmax`에서 정답 위치를 직접 꺼내 평균한 값도 5.777로 일치. 노트북 셀에서는 난수 상태가 달라 6.012였고, 두 값 모두 `ln(300)` 근처.
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험): `T = 4` causal mask에서 첫 행이 `[1, 0, 0, 0]`, 상삼각 weight가 전부 0, nan 없음. 뒤쪽 token을 바꿔도 앞쪽 출력이 변하지 않음(single-head와 multi-head 테스트). `mask = None`이나 `causal_mask=False`이면 미래 위치에도 weight가 있음.
- multi-head 확인: weight shape `(B, H, T, T)`, 각 행의 합 1, 배치 간 독립, `W_query`·`W_key`·`W_value`·`out_proj` 모두에 gradient 도달. `W_query = W_key = W_value = I`로 두면 head `h`가 입력의 `h`번째 feature 구간만 사용하고 `sqrt(head_dim)`으로 나눔. 뒷쪽 feature만 바꾸면 head 1의 weight는 그대로이고 head 2만 바뀜.
- single-head attention 외부 검증: PyTorch 공식 `scaled_dot_product_attention`과 3·4·5차원 입력, mask 유무별로 비교해 최대 차이 `4e-07` 이하.
- multi-head attention 외부 검증: 같은 가중치를 넣은 `torch.nn.MultiheadAttention`과 비교해 출력과 head별 weight의 최대 차이 `6e-08` (causal·mask 없음 모두).
- Block 확인: LayerNorm이 `[2, 4, 6, 8]`을 `[-1.34, -0.45, 0.45, 1.34]`(평균 0, 표준편차 1)로 만들고 `nn.LayerNorm`과 같음(분산 0인 벡터 포함). FeedForward는 `32 → 128 → 32`이고 token 0을 바꿔도 나머지 위치의 출력이 그대로이며, GELU를 빼면 `f(2x) − f(0) = 2(f(x) − f(0))`가 성립해 선형이 됨. Block은 attention과 FeedForward 두 sublayer의 출력을 0으로 만들면 출력이 입력과 같고(shortcut), 손으로 쓴 pre-LN 계산과 일치하며, 미래 token을 바꿔도 과거 출력이 그대로(causal)임.
- BPE 외부 검증: Smoke(vocab 300)와 Light(vocab 1000)를 직접 학습한 결과가 제공 vocabulary와 merge 순서·token이 모두 일치. `"aaabdaaabac"`의 merges `[(101, 101), (101, 102), (260, 261)]`, encode `[262, 104, 262, 101, 103]`이 손계산과 일치.
- tiny-batch overfit: 초기 loss **5.674** -> 최종 loss **0.0030** (**200** step, `(2, 8)` batch 하나, AdamW lr 3e-3). token shift부터 loss까지 gradient가 연결되었음을 확인하는 디버깅 절차이며, 일반화 성능을 보장하지는 않습니다.

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 | 5천 자, 1 epoch, train 270 / val 55 sample, batch 4 | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 1000 | 64 | 660,224 | 800 | 10만 자, 5 epoch, train 1,282 / val 128 sample, batch 8, 제공 vocabulary | 7.094 → 5.459 | 7.063 → 5.632 |
| Basic | 3000 | 128 | 2,954,112 | 784 | 약 138만 자(train 전체), 2 epoch 완료, train 6,281 / val 557 sample, batch 16, 직접 학습한 vocabulary | 8.161 → 6.741 | 8.162 → 6.805 |

- 실행 환경 (로컬 CPU / Colab GPU 등): 로컬 Windows, NVIDIA GeForce RTX 4060 Laptop GPU(8GB), Python 3.12.16, PyTorch 2.14.1 (CUDA 13.0). 학습은 GPU(cuda). Light는 BPE encode 17.8초, 학습 31초. loss는 평가 지점 값(첫 step과 마지막 평가 step, Smoke 60 / Light 700 / Basic 600)이며 Smoke·Light는 노트북 실행값, Basic은 노트북의 Basic 셀 코드를 `RUN_BASIC = True`로 실행한 값.
- Basic 소요 시간(총 약 62분): BPE vocabulary 학습 2,779초(약 46분), encode 854초(약 14분), GPU 학습 약 1분. 시간 대부분은 순수 Python BPE(CPU)이며, vocabulary는 `data/nsmc_bpe_vocab_basic.json`에 저장되어 다음부터 재사용됨.
- Basic 학습 후 validation 전체 loader loss: 6.374 (표의 값은 마지막 평가 step 600 시점이고 학습은 784 step까지 진행).
- 규모 간 loss 비교 주의: vocabulary 크기가 달라 초기값이 `ln(V)`(300: 5.70, 1000: 6.91, 3000: 8.01)부터 다르므로 Basic의 loss가 Light보다 크다고 더 나쁜 모델이라고 볼 수 없음. 각 규모 안에서의 감소량으로 확인함.
- loss curve:

  ![Smoke loss](docs/loss_smoke.png)
  ![Light loss](docs/loss_light.png)
  ![Basic loss](docs/loss_basic.png)

- Smoke에서 관찰: prompt `이 영화는`의 greedy 40 token(context 32 초과, 길이 4 → 44)은 깨진 문자(`�`)가 반복됨. vocabulary가 300이라 대부분 byte 단위 token이고 학습이 짧아 올바른 UTF-8 byte 순서를 만들지 못한 것으로 보임.
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과): Basic, prompt `이 영화는`, greedy 40 token → `이 영화는 그려다~ anamintinananaintintintintintintint…`. 영문 조각이 반복됨. 2 epoch(784 step)만 학습한 모델에 greedy를 써서 같은 token 흐름에 갇힌 것으로 보임. 1 epoch 시점에는 `이 영화는가고한가 이해을 너무한가고…`처럼 한글 조사 조각이 반복되었음.
- 비교: Light, prompt `이 영화는`, greedy 40 token → `이 영화는지 / 이다. / 이런이 없는 이야기이다... / 다... / 시는 ㅋㅋ / 한 이야기 / 정말 / 이 있어이 있다... / 이 없는건지않`. 자연스럽지는 않지만 Smoke와 달리 한글 token이 만들어짐. 학습 초기(1~2 epoch)에는 `이는이는`이 반복되다가 4 epoch 이후 다양해짐.
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch): Light backbone, train 4,000 / val 800, max_length 64, 3 epoch, batch 16, AdamW lr 5e-4. 학습 parameter 198,402 / 전체 532,482. 비교용 Smoke backbone은 train 2,000 / val 500, max_length 32, 2 epoch (50,050 / 121,090).
- 감성 분류 loss, 관찰 정확도, 예측 예시:
  - Light(subset 전체 재평가): loss train 0.522 / val 0.682, 정확도 train 75.05% / **val 59.13%**. val에서 다수 class만 찍으면 51.8%이므로 그보다 약간 높음. train과 val의 차이가 커서 과적합으로 보임.
  - Smoke: loss train 0.693 / val 0.697(`ln 2` ≈ 0.693), 정확도 val 50.80%로 무작위 수준.
  - Light 예측 예시(val 앞 5개 중 4개 정답): `이제서야 보게된 대 명작…` 긍정→긍정, `블랙 코미디가 싫어요.` 부정→부정, `개재미없다. 감독의 연출력의 한계` 부정→**긍정(오답)**.

### 선택 심화 — 감성 분류 학습 데이터 수 비교

**계기:** 4,000개로 학습한 분류기가 `재밌었던 영화`를 부정, `시간이 아까운 최악의 영화`를 긍정으로 판단했습니다. 코드 문제인지 데이터 부족인지 확인했습니다.

**조건:** 같은 코드, 같은 Light backbone, seed 42, max_length 64, 3 epoch, batch 16, AdamW lr 5e-4에서 학습 리뷰 수만 4,000 → 20,000으로 바꿨습니다. 평가는 학습에 쓰지 않은 test 앞 2,000개(긍정 51.3%)입니다.

| 항목 | 4,000개 | 20,000개 |
|---|---|---|
| test 2,000개 정확도 | 61.45% | **69.35%** |
| `재밌었던 영화` (긍정 확률) | 27% (오답) | 88% |
| `정말 재미있는 영화였다` | 50% | 93% |
| `최고의 영화` | 67% | 80% |
| `시간이 아까운 최악의 영화` | 92% (오답) | 9% |
| `너무 지루하고 재미없다` | 24% | 5% |

**관찰:** 데이터를 늘리자 test 정확도가 약 8%p 올랐고 위 다섯 문장이 모두 맞았습니다. 4,000개에서의 오답은 구현 오류보다 데이터 부족(과적합)의 영향으로 보입니다.

**한계:** 조건별로 한 번씩만 실행했습니다. epoch를 고정했으므로 데이터와 함께 update 횟수도 늘었습니다(약 750 → 3,750 step). 평가 출력 간격이 두 실행에서 달라 batch 순서가 완전히 같지는 않습니다. 직접 고른 다섯 문장은 예시일 뿐이며, 69%이므로 여전히 약 10개 중 3개는 틀립니다. 위 규모별 실행의 수치는 노트북 설정(4,000개) 그대로입니다.

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| `UnicodeEncodeError: 'cp949' codec can't encode character '—'` (`selfcheck`를 `subprocess`로 실행해 출력을 캡처할 때) | `subprocess.run([python, "tools/selfcheck.py", "--day", "1"], capture_output=True, text=True)` | tensor 문제가 아님. 출력 문자열의 em dash(`—`)가 인코딩되지 않아 returncode 1 | Windows에서 파이프로 캡처한 stdout의 기본 인코딩이 로케일(cp949)이어서 em dash를 표현하지 못함 | 코드는 두지 않고 `gpt-lab` 환경에 `PYTHONUTF8=1` 설정. 같은 입력의 returncode 0 |
| Light BPE 학습이 93초로 과제 참고값(약 12초, Apple Silicon)보다 느림 | `BPETokenizer(vocab_size=1000).train(corpus[:100000])` | 불변조건은 유지됨: merges가 제공 vocabulary와 일치 | `merge_pair`가 위치마다 `(ids[i], ids[i+1])` tuple을 새로 만들고 쌍 세기도 느림 | tuple 없이 두 값을 따로 비교하는 방식으로 변경해 48.8초. 이후 정리의 설명에 맞춰 `get_pair_counts`를 직접 세는 반복문으로 바꿔 60.5초. 두 경우 모두 제공 vocabulary와 일치. Basic 규모에서는 vocabulary 학습 2,779초, encode 854초 |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

코치님 안내: 구현이 너무 어렵거나 이해 방식이 다르면 AI로 코드를 구현해도 된다. `HINTS.md`는 사용하지 않았습니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| 교재·참고 영상 | (작성 필요: 읽은 범위와 본 자료) | | |
| AI (Claude) | 환경 설정(Conda `gpt-lab`, PyTorch, 데이터), 저장소·PR 작업 | 과제 안내의 설치 절차 확인 | `selfcheck --day 1` 실행, GPU 인식과 데이터 생성 확인 |
| AI (Claude) | Day 2 BPE 구현 요청 (`get_pair_counts`, `merge_pair`, `train` 병합 루프) | `내용 정리.md`에 BPE 원리, 손계산, 구현 체크포인트를 먼저 작성 | 테스트 17개, 제공 vocabulary와 merge 비교, 손계산 예시, 한글 round-trip |
| AI (Claude) | Day 3 `GPTDatasetV1` 슬라이딩 윈도 구현 요청 | `내용 정리.md`에 input·target·stride, 경계 조건을 먼저 작성 | 테스트 6개, 정리의 예시 2개와 비교, 실제 BPE로 `input[1:] == target[:-1]` 확인 |
| AI (Claude) | Day 4 `scaled_dot_product_attention` 구현 요청 | `내용 정리.md`에 Q·K·V, `sqrt(D)`, `-inf`, dropout을 먼저 작성 | 테스트 10개, 정리의 계산 예시와 비교, PyTorch 공식 구현과 비교 |
| AI (Claude) | Day 5 `MultiHeadAttention.forward` 구현 요청 | `내용 정리.md`에 multi-head의 head 분리·결합과 `out_proj`를 먼저 작성 | 테스트 12개, `nn.MultiheadAttention`과 출력·weight 비교, head 분리 실험(feature 구간 변경) |
| AI (Claude) | Day 6 `LayerNorm.forward`, `FeedForward.__init__`, `TransformerBlock.forward` 구현 요청 | `내용 정리.md`에 정규화 방향, 확장·비선형·축소, pre-LN과 shortcut을 먼저 작성 | 테스트 13개, 정리의 `[2, 4, 6, 8]` 계산과 비교, `nn.LayerNorm`과 비교, sublayer 출력 0일 때 shortcut 확인, 손으로 쓴 pre-LN과 비교 |
| AI (Claude) | Day 7 `GPTModel.forward`, `generate_text_simple`, `calc_loss_batch` 구현과 Smoke 실행 요청 | `내용 정리.md`에 GPTModel shape 흐름, loss 펼치기와 `ln(V)`, greedy 생성 4단계를 먼저 작성 | 테스트 28개, 초기 loss와 `ln(300)` 비교, `-log_softmax` 직접 계산과 비교, tiny-batch overfit, Smoke 학습의 loss 감소, 생성 길이·결정성 확인 |
| AI (Claude) | Day 8 `prepare_for_classification`, `last_token_logits` 구현과 Smoke·Light 실행 요청 | `내용 정리.md`에 padding, 동결·교체·일부 학습, 마지막 유효 위치 선택을 먼저 작성 | 테스트 11개, 전체 84개, 노트북 코드 셀 전체 실행, padding 길이에 따른 결과 비교, 다수 class 기준 정확도와 비교 |
| AI (Claude) | `재밌었던 영화`가 부정으로 나오는 원인 확인 (선택 심화: 학습 데이터 수 비교) | 체험 화면에 문장을 직접 넣어 오답을 발견 | AI가 같은 코드로 4,000개와 20,000개를 학습해 test 2,000개 정확도와 예시 문장 비교 |
| AI (Claude) | `내용 정리.md` 검토 요청 (오류·보완 지적) | 정리를 직접 작성 | 지적 사항을 실제 코드·테스트와 대조한 뒤 직접 수정 (예: decode 동작, input·target 설명, `AABB`의 ID) |

---

## 7. 회고

- 이해한 개념: (Day 5~8 이후 직접 작성)
- 남은 질문:
- 다시 구현할 때 확인할 것:
