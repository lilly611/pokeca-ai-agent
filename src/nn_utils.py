import os
import torch
import numpy as np
from cg.api import Observation, OptionType, AreaType, all_card_data, all_attack

def read_deck_csv(file_path="deck.csv") -> list[int]:
    if not os.path.exists(file_path):
        file_path = "/kaggle_simulations/agent/" + file_path
    with open(file_path, "r") as file:
        csv = file.read().split("\n")
    return [int(csv[i]) for i in range(60)]

all_cards = all_card_data()
all_attacks = all_attack()
attack_cost_map = {a.attackId: len(a.energies) for a in all_attacks}
CARD_PRIZE_MAP = {}
CARD_MAX_ENERGY_COST = {}
CARD_MAX_DAMAGE = {}

for c in all_cards:
    CARD_PRIZE_MAP[c.cardId] = 3 if c.megaEx else 2 if c.ex else 1
    costs = [attack_cost_map.get(aid, 0) for aid in c.attacks]
    CARD_MAX_ENERGY_COST[c.cardId] = max(costs) if costs else 0
    damages = [0]
    for aid in c.attacks:
        atk = next((a for a in all_attacks if a.attackId == aid), None)
        if atk and atk.damage is not None:
            damages.append(atk.damage)
    CARD_MAX_DAMAGE[c.cardId] = max(damages)

def setup_nn_env(deck_file="deck.csv"):
    deck_cards = read_deck_csv(deck_file)
    unique_ids = sorted(list(set(deck_cards)))
    num_unique = len(unique_ids)
    id_to_index = {card_id: idx for idx, card_id in enumerate(unique_ids)}
    dim_in = 0
    dim_out = num_unique * 2 + 31
    return deck_cards, id_to_index, num_unique, dim_in, dim_out

def get_offsets(num_unique):
    PLAY_OFFSET = 0
    ATTACH_OFFSET = PLAY_OFFSET + num_unique
    EVOLVE_OFFSET = ATTACH_OFFSET + 6
    ABILITY_OFFSET = EVOLVE_OFFSET + 6
    CARD_FIELD_OFFSET = ABILITY_OFFSET + 6
    CARD_ID_OFFSET = CARD_FIELD_OFFSET + 6
    ATTACK_OFFSET = CARD_ID_OFFSET + num_unique
    RETREAT_OFFSET = ATTACK_OFFSET + 3
    END_OFFSET = RETREAT_OFFSET + 1
    YES_OFFSET = END_OFFSET + 1
    NO_OFFSET = YES_OFFSET + 1
    return PLAY_OFFSET, ATTACH_OFFSET, EVOLVE_OFFSET, ABILITY_OFFSET, CARD_FIELD_OFFSET, CARD_ID_OFFSET, ATTACK_OFFSET, RETREAT_OFFSET, END_OFFSET, YES_OFFSET, NO_OFFSET

def get_action_index(obs, option, id_to_index):
    num_unique = len(id_to_index)
    PLAY_OFFSET, ATTACH_OFFSET, EVOLVE_OFFSET, ABILITY_OFFSET, CARD_FIELD_OFFSET, CARD_ID_OFFSET, ATTACK_OFFSET, RETREAT_OFFSET, END_OFFSET, YES_OFFSET, NO_OFFSET = get_offsets(num_unique)

    def get_field_idx(area, index):
        if area == AreaType.ACTIVE: return 0
        if area == AreaType.BENCH: return 1 + index
        return 0

    opt_type = option.type
    if opt_type == OptionType.PLAY:
        my_player = obs.current.players[obs.current.yourIndex]
        if my_player.hand is not None and option.index is not None and option.index < len(my_player.hand):
            card = my_player.hand[option.index]
            if card.id in id_to_index: return PLAY_OFFSET + id_to_index[card.id]
        return PLAY_OFFSET
    elif opt_type == OptionType.ATTACH: return ATTACH_OFFSET + get_field_idx(option.inPlayArea, option.inPlayIndex)
    elif opt_type == OptionType.EVOLVE: return EVOLVE_OFFSET + get_field_idx(option.inPlayArea, option.inPlayIndex)
    elif opt_type == OptionType.ABILITY: return ABILITY_OFFSET + get_field_idx(option.area, option.index)
    elif opt_type == OptionType.CARD:
        if option.area in (AreaType.ACTIVE, AreaType.BENCH): return CARD_FIELD_OFFSET + get_field_idx(option.area, option.index)
        else:
            if option.cardId is not None and option.cardId in id_to_index: return CARD_ID_OFFSET + id_to_index[option.cardId]
            return CARD_ID_OFFSET
    elif opt_type == OptionType.ATTACK:
        my_player = obs.current.players[obs.current.yourIndex]
        if len(my_player.active) > 0 and my_player.active[0] is not None:
            atk_list = next((c.attacks for c in all_cards if c.cardId == my_player.active[0].id), [])
            if option.attackId in atk_list: return ATTACK_OFFSET + min(atk_list.index(option.attackId), 2)
        return ATTACK_OFFSET
    elif opt_type == OptionType.RETREAT: return RETREAT_OFFSET
    elif opt_type == OptionType.YES: return YES_OFFSET
    elif opt_type == OptionType.NO: return NO_OFFSET
    elif opt_type == OptionType.END: return END_OFFSET
    return END_OFFSET

def get_sb3_state(obs, id_to_index, num_unique_cards, dim_out, pending_actions=None):
    if pending_actions is None:
        pending_actions = []

    MAX_TOKENS = 120
    TOKEN_DIM = 50

    if obs is None or obs.current is None:
        return {
            "global": np.zeros(32, dtype=np.float32),
            "tokens": np.zeros((MAX_TOKENS, TOKEN_DIM), dtype=np.float32),
            "action_mask": np.zeros(dim_out, dtype=np.float32)
        }

    my_player = obs.current.players[obs.current.yourIndex]
    opp_player = obs.current.players[1 - obs.current.yourIndex]

    def hand_bins(count):
        return [1.0 if count == 0 else 0.0, 1.0 if 1<=count<=2 else 0.0, 1.0 if 3<=count<=5 else 0.0, 1.0 if count>=6 else 0.0]
    def thermo_deck(count):
        return [1.0 if count >= th else 0.0 for th in range(10, 70, 10)]

    glob = []
    glob.extend(hand_bins(my_player.handCount))
    glob.extend(hand_bins(opp_player.handCount))
    glob.extend(thermo_deck(my_player.deckCount))
    glob.extend(thermo_deck(opp_player.deckCount))
    glob.extend([len(my_player.prize)/6.0, len(opp_player.prize)/6.0])

    my_active_hp = my_player.active[0].hp if len(my_player.active) > 0 and my_player.active[0] is not None else 0
    opp_active_hp = opp_player.active[0].hp if len(opp_player.active) > 0 and opp_player.active[0] is not None else 0
    my_dmg = CARD_MAX_DAMAGE.get(my_player.active[0].id, 0) if len(my_player.active) > 0 and my_player.active[0] is not None else 0
    opp_dmg = CARD_MAX_DAMAGE.get(opp_player.active[0].id, 0) if len(opp_player.active) > 0 and opp_player.active[0] is not None else 0

    hp_margin = (my_active_hp - opp_dmg + 400.0) / 800.0
    hits_to_ko = (opp_active_hp / my_dmg) if my_dmg > 0 else 10.0
    glob.extend([hp_margin, min(hits_to_ko, 10.0) / 10.0])
    while len(glob) < 32: glob.append(0.0)

    tokens = []
    def thermo_hp(hp):
        return [1.0 if hp >= th else 0.0 for th in range(10, 410, 10)]

    def add_token(ttype, card, hp=0, energy=0):
        if len(tokens) >= MAX_TOKENS: return
        t = [0.0]*8
        t[ttype] = 1.0
        c_idx = id_to_index.get(card.id, -1) if card is not None else -1
        t.append(float(c_idx))
        t.extend(thermo_hp(hp))
        t.append(energy / 10.0)
        tokens.append(t)

    if len(my_player.active) > 0 and my_player.active[0] is not None:
        add_token(0, my_player.active[0], my_player.active[0].hp, len(my_player.active[0].energies))
    else: add_token(0, None)

    for i in range(5):
        if i < len(my_player.bench) and my_player.bench[i] is not None:
            add_token(1, my_player.bench[i], my_player.bench[i].hp, len(my_player.bench[i].energies))
        else: add_token(1, None)

    if len(opp_player.active) > 0 and opp_player.active[0] is not None:
        add_token(2, opp_player.active[0], opp_player.active[0].hp, len(opp_player.active[0].energies))
    else: add_token(2, None)

    for i in range(5):
        if i < len(opp_player.bench) and opp_player.bench[i] is not None:
            add_token(3, opp_player.bench[i], opp_player.bench[i].hp, len(opp_player.bench[i].energies))
        else: add_token(3, None)

    if my_player.hand is not None:
        for c in my_player.hand: add_token(4, c)

    if obs.current.stadium:
        for c in obs.current.stadium: add_token(5, c)

    if my_player.discard:
        for c in my_player.discard: add_token(6, c)

    if opp_player.discard:
        for c in opp_player.discard: add_token(7, c)

    while len(tokens) < MAX_TOKENS: tokens.append([0.0]*TOKEN_DIM)

    mask = np.zeros(dim_out, dtype=np.float32)
    if obs.select is not None:
        for i, opt in enumerate(obs.select.option):
            if i in pending_actions: continue
            idx = get_action_index(obs, opt, id_to_index)
            if idx < dim_out: mask[idx] = 1.0

    return {
        "global": np.array(glob, dtype=np.float32),
        "tokens": np.array(tokens, dtype=np.float32),
        "action_mask": mask
    }
