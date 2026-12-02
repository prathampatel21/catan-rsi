"""Public Catan state serialization and exact numbered-index token checks.

Do not use raw game/state repr: these contain opponents' hidden cards and deck order.
The one-forward numeric-index protocol is deliberately rejected if any index
is not exactly one token following the encoded prompt.
"""
import json

RESOURCES = ("WOOD", "BRICK", "SHEEP", "WHEAT", "ORE")
DEV_CARDS = ("KNIGHT", "MONOPOLY", "ROAD_BUILDING", "YEAR_OF_PLENTY", "VICTORY_POINT")
PUBLIC_FIELDS = ("VICTORY_POINTS", "PLAYED_KNIGHT", "HAS_ARMY", "HAS_ROAD", "LONGEST_ROAD_LENGTH")


def plain(value):
    if hasattr(value, "name"):
        return value.name
    if isinstance(value, (tuple, list)):
        return [plain(item) for item in value]
    if isinstance(value, dict):
        return {str(plain(k)): plain(v) for k, v in value.items()}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"Unsupported public value: {type(value).__name__}")


def serialize_state(game):
    state, board = game.state, game.state.board
    actor = state.current_color()
    players = []
    for color in state.colors:
        key = f"P{state.color_to_index[color]}"
        ps = state.player_state
        resource_hand = {r: ps[f"{key}_{r}_IN_HAND"] for r in RESOURCES}
        dev_hand = {d: ps[f"{key}_{d}_IN_HAND"] for d in DEV_CARDS}
        entry = {"color": color.name, "public": {f: ps[f"{key}_{f}"] for f in PUBLIC_FIELDS}}
        if color == actor:
            entry.update(resources=resource_hand, development_cards=dev_hand,
                         actual_victory_points=ps[f"{key}_ACTUAL_VICTORY_POINTS"])
        else:
            entry.update(resource_count=sum(resource_hand.values()), development_count=sum(dev_hand.values()))
        players.append(entry)
    tiles = [{"id": tile.id, "resource": tile.resource, "number": tile.number,
              "nodes": list(tile.nodes.values()), "coordinate": list(coord)}
             for coord, tile in sorted(board.map.land_tiles.items())]
    ports = [{"resource": r, "nodes": sorted(nodes)} for r, nodes in
             sorted(board.map.port_nodes.items(), key=lambda item: str(item[0]))]
    buildings = [{"node": node, "piece": plain(piece)} for node, piece in sorted(board.buildings.items())]
    roads = [{"edge": list(edge), "piece": plain(piece)} for edge, piece in sorted(board.roads.items())]
    actions = [{"index": i, "type": action.action_type.name, "value": plain(action.value)}
               for i, action in enumerate(game.playable_actions)]
    return {"actor": actor.name, "turn": state.num_turns, "prompt": state.current_prompt.name,
            "robber_coordinate": list(board.robber_coordinate), "land": tiles,
            "ports": ports, "buildings": buildings, "roads": roads,
            "players": players, "legal_actions": actions}


def make_prompt(game, tokenizer, small_model=False):
    text = ("Choose one legal Catan action. Reply only with its numeric index. "
            "Public board and current player's private hand follow.\n" +
            json.dumps(serialize_state(game), separators=(",", ":"), sort_keys=True))
    options = {"tokenize": False, "add_generation_prompt": True}
    if small_model:
        options["enable_thinking"] = False
    return tokenizer.apply_chat_template([{"role": "user", "content": text}], **options) + "Choice:"


def numeric_continuations(tokenizer, prompt, count):
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    choices = []
    failures = []
    for i in range(count):
        full = tokenizer.encode(prompt + str(i), add_special_tokens=False)
        if full[:len(prefix)] != prefix:
            failures.append((i, "prefix retokenized", full[max(0, len(prefix)-3):]))
            continue
        suffix = full[len(prefix):]
        if len(suffix) != 1:
            failures.append((i, "not one token", suffix))
        else:
            choices.append(suffix[0])
    if len(set(choices)) != len(choices):
        failures.append((-1, "non-unique continuation tokens", choices))
    return prefix, choices, failures
