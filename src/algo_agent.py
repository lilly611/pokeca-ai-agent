import os
import random

from cg.api import Observation, to_observation_class, OptionType, AreaType, all_card_data, CardType
from cg.nn_utils import read_deck_csv

ALL_CARDS = {card.cardId: card for card in all_card_data()}

# 全体的な行動の基本優先度
PRIORITY = {
    OptionType.ABILITY: 51,
    OptionType.PLAY: 70,
    OptionType.EVOLVE: 100,
    OptionType.ATTACH: 80,
    OptionType.ATTACK: 15,    # 攻撃
    OptionType.RETREAT: -10,  # 基本は絶対に逃げない設定にする
    OptionType.END: 5
}

def create_alg_agent(deck_file="deck.csv"):
    deck_cards = read_deck_csv(deck_file)

    def alg_agent(obs_dict: dict) -> list[int]:
        obs = to_observation_class(obs_dict)
        if obs.select == None:
            return deck_cards

        options = obs.select.option
        my_player = obs.current.players[obs.current.yourIndex]

        # 自分がピンチかどうか（HP40%以下）
        is_danger = False
        if len(my_player.active) > 0 and my_player.active[0] is not None:
            active_pokemon = my_player.active[0]
            if active_pokemon.hp <= active_pokemon.maxHp * 0.4:
                is_danger = True

        best_index = 0
        best_priority = -999

        for i, option in enumerate(options):
            opt_type = option.type
            current_priority = PRIORITY.get(opt_type, 50)

            # サポートカードの使用優先度
            if opt_type == OptionType.PLAY:
                if option.index is not None and my_player.hand is not None and len(my_player.hand) > option.index:
                    hand_card = my_player.hand[option.index]
                    card_data = ALL_CARDS.get(hand_card.id)
                    if card_data is not None:
                        if card_data.cardType == CardType.SUPPORTER:
                            if hand_card.id == 1227: # リーリエを少し優先
                                current_priority = 52
                            else:
                                current_priority = 51

            # 【改善1】逃げるかどうかの判定
            if opt_type == OptionType.RETREAT and is_danger:
                best_bench_score = 0
                # ベンチに優秀な後続（アタッカー）がいるかチェックする
                for bench_poke in my_player.bench:
                    if bench_poke is None: continue
                    score = 0
                    if bench_poke.maxHp >= 120:
                        score += 20
                    score += len(bench_poke.energies) * 40 # エネルギーがついていることを超重視

                    if score > best_bench_score:
                        best_bench_score = score

                # スコアが40以上（エネ1個以上、またはHP120以上のEX等）なら逃げる価値あり
                if best_bench_score >= 40:
                    current_priority = 85
                else:
                    # 後続がいないなら逃げずに特攻して死ぬ（エネの無駄遣い防止）
                    current_priority = -10

            # 【改善2＆3】場に出すポケモン、およびサーチするカードの選択
            if opt_type == OptionType.CARD:
                # ① 自分のベンチから選ぶ場合（逃げ先や、死に出し）
                if option.area == AreaType.BENCH and len(my_player.bench) > option.index:
                    bench_poke = my_player.bench[option.index]
                    current_priority += len(bench_poke.energies) * 50
                    if bench_poke.maxHp >= 120:
                        current_priority += 30

                # ② デッキ等からカードを選ぶ場合（サーチカードの効果）
                elif option.cardId is not None:
                    card_data = ALL_CARDS.get(option.cardId)
                    if card_data is not None:
                        # ポケモンの場合、EXなどの強力なカードを優先して持ってくる
                        if card_data.cardType == CardType.POKEMON:
                            if card_data.megaEx or card_data.ex:
                                current_priority += 40
                            if card_data.maxHp >= 120:
                                current_priority += 20
                        # トレーナーズやグッズの場合も少し優先
                        elif card_data.cardType in [CardType.SUPPORTER, CardType.ITEM, CardType.STADIUM]:
                            current_priority += 30

            # エネルギーをつける先の選択
            if opt_type == OptionType.ATTACH:
                target_pokemon = None
                if option.inPlayArea == AreaType.ACTIVE:
                    if len(my_player.active) > option.inPlayIndex and my_player.active[option.inPlayIndex] is not None:
                        target_pokemon = my_player.active[option.inPlayIndex]
                elif option.inPlayArea == AreaType.BENCH:
                    if len(my_player.bench) > option.inPlayIndex:
                        target_pokemon = my_player.bench[option.inPlayIndex]

                if target_pokemon is not None:
                    attached_energies = len(target_pokemon.energies)
                    if attached_energies >= 2:
                        current_priority = 10 # すでに十分ついているなら優先度を下げる
                    else:
                        if option.inPlayArea == AreaType.ACTIVE:
                            current_priority = 85
                        else:
                            if target_pokemon.maxHp >= 120:
                                current_priority = 80
                            else:
                                current_priority = 40

            if current_priority > best_priority:
                best_priority = current_priority
                best_index = i

         # 選択肢が1つもない場合は、空のリストを返す
        if len(obs.select.option) == 0:
            return []
        if obs.select.maxCount == 1:
            return [best_index]
        else:
            # 選択肢の数とmaxCountのうち、小さい方をターゲット数にする（エラー防止）
            target_count = min(len(obs.select.option), obs.select.maxCount)
            return random.sample(list(range(len(obs.select.option))), target_count)
    return alg_agent
