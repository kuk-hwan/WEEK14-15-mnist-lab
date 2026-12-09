# -*- coding: utf-8 -*-
"""
UTF-8 byte-level BPE 토크나이저.

[학생 구현] get_pair_counts, merge_pair, BPETokenizer.train의 병합 루프  (합쳐서 약 17줄)
[제공]     그 외 전부 (특수 토큰, encode, decode, save, load)

get_pair_counts와 merge_pair는 torch도 UTF-8도 클래스 상태도 다루지 않는 순수 함수입니다.
train은 이 두 함수로 "가장 자주 붙어 나오는 pair를 새 token으로 등록"하는 과정을 반복합니다.
손으로 검산할 수 있으니, 막히면 tests/test_bpe.py의 예시를 종이에 써 보세요.
"""
import json
from pathlib import Path

PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN = "<pad>", "<unk>", "<bos>", "<eos>"
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]
SPECIAL_IDS = {t: i for i, t in enumerate(SPECIAL_TOKENS)}
BYTE_OFFSET = len(SPECIAL_TOKENS)
NUM_BYTES = 256


def get_pair_counts(ids: list[int]) -> dict[tuple[int, int], int]:
    """
    TODO 1 (약 3줄): 인접한 token pair가 몇 번 나오는지 셉니다.

    예시:
        get_pair_counts([1, 2, 1, 2, 3]) -> {(1, 2): 2, (2, 1): 1, (2, 3): 1}
        get_pair_counts([])              -> {}

    힌트: zip(ids, ids[1:])를 쓰면 인접 쌍을 순회할 수 있습니다.
    """
    counts: dict[tuple[int, int], int] = {}
    # 한 칸씩 옆으로 밀며 (앞 token, 뒤 token) 쌍을 셉니다.
    #   zip(ids, ids[1:]) : (0,1), (1,2), ... 위치의 이웃 쌍을 차례로 만듭니다.
    #   counts.get(pair, 0) + 1 : 처음 보는 쌍은 0에서 시작해 1을 더합니다.
    # [5, 5, 5]는 겹치는 위치도 각각 세므로 (5, 5)가 2회입니다.
    # 길이가 0이나 1이면 반복하지 않으므로 {}가 반환됩니다.
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """
    TODO 2 (약 7줄): ids에서 pair가 나타나는 모든 자리를 new_id 하나로 바꿉니다.

    예시:
        merge_pair([1, 2, 1, 2, 3], (1, 2), 99) -> [99, 99, 3]
        merge_pair([5, 5, 5],       (5, 5), 99) -> [99, 5]   # 겹쳐서 쓰지 않음
        merge_pair([1, 2, 3],       (7, 8), 99) -> [1, 2, 3]

    주의:
    - 왼쪽부터 훑으면서 매칭되면 두 칸을 건너뜁니다. 겹쳐서 치환하면 안 됩니다.
    - 입력 리스트를 제자리에서 수정하지 말고 새 리스트를 반환하세요.
    """
    first, second = pair
    merged: list[int] = []  # 입력 ids는 바꾸지 않고 새 리스트를 만듭니다.
    i, n = 0, len(ids)
    while i < n:  # i < n 이므로 짝이 없는 마지막 원소도 빠지지 않습니다.
        # 위치마다 tuple을 새로 만들지 않고 두 값을 차례로 비교합니다. (학습 속도에 영향이 큽니다)
        if ids[i] == first and i + 1 < n and ids[i + 1] == second:
            merged.append(new_id)
            i += 2  # 일치: 두 token을 모두 사용했으므로 2칸 이동 (겹쳐서 쓰지 않음)
        else:
            merged.append(ids[i])
            i += 1  # 불일치: 원래 token을 넣고 1칸 이동
    return merged


class BPETokenizer:
    def __init__(self, vocab_size: int = 3000):
        self.vocab_size = vocab_size
        self.id_to_token: dict[int, bytes] = {}
        self.token_to_id: dict[bytes, int] = {}
        self.merges: list[tuple[int, int]] = []
        self._init_special_tokens()

    def _init_special_tokens(self):
        self.id_to_token, self.token_to_id, self.merges = {}, {}, []
        for tok, idx in SPECIAL_IDS.items():
            b = tok.encode("utf-8")
            self.id_to_token[idx] = b
            self.token_to_id[b] = idx
        for v in range(NUM_BYTES):
            idx = BYTE_OFFSET + v
            b = bytes([v])
            self.id_to_token[idx] = b
            self.token_to_id[b] = idx

    def get_pad_id(self): return SPECIAL_IDS[PAD_TOKEN]
    def get_unk_id(self): return SPECIAL_IDS[UNK_TOKEN]
    def get_bos_id(self): return SPECIAL_IDS[BOS_TOKEN]
    def get_eos_id(self): return SPECIAL_IDS[EOS_TOKEN]
    def __len__(self): return len(self.id_to_token)

    def train(self, corpus: str):
        """
        TODO 3 (약 7줄): while 본문에서 merge 하나를 학습합니다.

        반복할 때마다:
          1) ids의 인접 pair 빈도를 셉니다. pair가 없으면 중단합니다.
          2) 가장 자주 나온 pair를 고릅니다. 빈도가 같으면 ID가 작은 pair를 고릅니다.
                 key=lambda p: (counts[p], -p[0], -p[1])
             이 규칙을 지켜야 제공된 data/*.json vocabulary와 같은 결과가 나옵니다.
          3) 가장 높은 빈도가 2 미만이면 중단합니다.
          4) 새 token을 등록합니다.
             - 새 ID는 현재 vocabulary 크기입니다. 260, 261, ... 순서로 늘어납니다.
             - 새 token의 bytes는 두 token의 bytes를 이어 붙인 값입니다.
             - id_to_token, token_to_id, merges 세 곳을 모두 갱신합니다.
          5) ids에서 그 pair를 새 ID로 병합합니다.

        encode는 merges를 학습 순서대로 다시 적용하며, k번째 merge의 ID를 260 + k로 계산합니다.
        따라서 merges의 순서와 새 ID 규칙이 어긋나면 encode 결과가 달라집니다.
        """
        # 1~2단계: 특수 token(ID 0~3)과 기본 byte(ID 4~259) 등록
        self._init_special_tokens()
        # 3단계: 입력 텍스트를 UTF-8 byte token ID(byte 값 + 4) 목록으로 변환
        ids = [b + BYTE_OFFSET for b in corpus.encode("utf-8")]

        # 4~6단계 반복. 종료 조건 1: vocabulary가 목표 크기에 도달
        while len(self.id_to_token) < self.vocab_size:
            # 4단계: 이웃한 쌍의 빈도 세기
            counts = get_pair_counts(ids)
            if not counts:  # 종료 조건 2: 남은 쌍이 없음 (token이 1개 이하)
                break

            # 5단계: 가장 자주 나온 쌍 선택. 빈도는 최대, 동률이면 ID는 최소여야 하므로
            #        ID에 -를 붙여 하나의 max()로 두 방향을 맞춥니다.
            best = max(counts, key=lambda p: (counts[p], -p[0], -p[1]))
            if counts[best] < 2:  # 종료 조건 3: 새 token을 등록하기 전에 중단
                break

            # 5단계: 새 ID(260부터 1씩 증가)로 등록
            new_id = len(self.id_to_token)
            # 두 token의 bytes를 이어 붙여 저장하므로, 저장된 값은 항상 원래 byte까지 펼쳐진 상태입니다.
            token = self.id_to_token[best[0]] + self.id_to_token[best[1]]
            self.id_to_token[new_id] = token
            self.token_to_id[token] = new_id
            self.merges.append(best)  # 학습 순서 기록: encode가 이 순서대로 다시 적용합니다.

            # 5단계: token 목록에서 선택한 쌍을 새 ID로 병합
            ids = merge_pair(ids, best, new_id)
        return self

    def save(self, path):
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"vocab_size": self.vocab_size,
                   "id_to_token": {str(k): list(v) for k, v in self.id_to_token.items()},
                   "merges": [list(p) for p in self.merges]}
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def load(self, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        self.vocab_size = payload["vocab_size"]
        self.id_to_token = {int(k): bytes(v) for k, v in payload["id_to_token"].items()}
        self.token_to_id = {v: k for k, v in self.id_to_token.items()}
        self.merges = [tuple(p) for p in payload["merges"]]
        return self

    def encode(self, text: str, add_bos_eos: bool = False) -> list[int]:
        ids = [b + BYTE_OFFSET for b in text.encode("utf-8")]
        for rank, pair in enumerate(self.merges):
            ids = merge_pair(ids, pair, BYTE_OFFSET + NUM_BYTES + rank)
        if add_bos_eos:
            ids = [self.get_bos_id()] + ids + [self.get_eos_id()]
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        out = bytearray()
        for i in ids:
            if skip_special and i in (0, 1, 2, 3):
                continue
            out += self.id_to_token.get(i, b"")
        return out.decode("utf-8", errors="replace")
