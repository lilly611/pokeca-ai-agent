import os
import torch
import torch.nn as nn
from cg.api import Observation, to_observation_class, OptionType

# ユーティリティをインポート
from cg.nn_utils import setup_nn_env, get_state_tensor, get_action_index

# ★ 学習に使ったデッキファイルを指定！
DECK_FILE = "fu_deck.csv"
deck_cards, ID_TO_INDEX, NUM_UNIQUE_CARDS, dim_in, dim_out = setup_nn_env(DECK_FILE)

# ★ モデルの定義（ディープラーニング版）
model = nn.Sequential(
    nn.Linear(dim_in, 256),
    nn.ReLU(),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Linear(128, dim_out)
)

model_path = "cg/fu_model.pth"
if not os.path.exists(model_path):
    model_path = "/kaggle_simulations/agent/cg/fu_model.pth"

try:
    model.load_state_dict(torch.load(model_path))
except Exception as e:
    pass

model.eval()

def agent(obs_dict: dict) -> list[int]:
    obs = to_observation_class(obs_dict)
    if obs.select == None: return deck_cards

    state = get_state_tensor(obs, ID_TO_INDEX, NUM_UNIQUE_CARDS)

    with torch.no_grad():
        action_scores = model(state)

    options = obs.select.option
    scored_options = []

    for i in range(len(options)):
        opt = options[i]
        idx = get_action_index(obs, opt, ID_TO_INDEX)

        # 有効なアクションの場合のみスコアを採用
        if opt.type in [OptionType.EVOLVE, OptionType.ATTACH, OptionType.RETREAT, OptionType.ATTACK, OptionType.PLAY, OptionType.CARD, OptionType.ABILITY, OptionType.END]:
            score = action_scores[idx].item()
        else:
            score = -100.0

        scored_options.append((score, i))

    scored_options.sort(reverse=True, key=lambda x: x[0])

    # 基本的に取れる最大数（maxCount）まで選ぶ！
    target_count = obs.select.maxCount
    best_actions = []

    # 選択肢の数と maxCount のうち、小さい方の数だけ選ぶ（エラー防止）
    for k in range(min(target_count, len(scored_options))):
        best_actions.append(scored_options[k][1])

    return best_actions
