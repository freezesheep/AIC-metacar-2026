"""按竞赛附件三 A.4 拆分文本。保留评分用原句与措辞，数值另存供后续导航使用。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from unicodedata import normalize

_PREFIX = re.compile(
    r"请?(?P<time>(?:最迟在|最晚在|限定在|限时|须在|需在|要求在|务必在|在)?"
    r"(?P<seconds>\d{1,4}(?:\.\d+)?)秒(?:的?(?:时间(?:限制|范围)?|时限|限时))?[以之]?内)"
    r"[，,]?请?(?P<verb>(?:到达|抵达|去到|找到|寻找|前往|驶往|驶入|驶至|行驶至|停入|停到|开到)"
    r"(?:并且?(?:停入|驶入|停到))?)"
)
_PARK = re.compile(r"(?:并且|并)?(完成泊车|规范停车|规范泊车|停好车|停车|泊车|停稳)$")
_LIMIT = re.compile(
    r"(\d+(?:\.\d+)?)(?:km[/／]h|公里[/／]小时|千米[/／]小时|公里每小时)", re.IGNORECASE
)
_CLAUSE = re.compile(r"[，,；;]|(?=并且全程|行驶全程|全程|途中|沿途|限速)")
_UNIT = re.compile(r"([零〇一二两三四五六七八九十\d]+)单元")
_BUILDING = re.compile(r"([A-Z]|\d+|[一二三四五六七八九十]+)(?:栋|幢|号楼)")
_GATE = re.compile(r"的?([东西南北])(?:[侧面边]的?)?(?:入口|大?门(?:口|入口)?)$")
_SLOT = re.compile(r"(?<![A-Z0-9])([0-9]+)号(?:停车位|车位)$")
_PARKING_SUFFIX = re.compile(r"(?:附近|旁边|旁)?的?(?:停车区|停车场|空|可用|停车位|车位)")


@dataclass(frozen=True)
class Instruction:
    ocr_text: str
    time_phrase: str
    location_phrase: str
    action_phrase: str
    deadline_s: float
    speed_limit_kmh: float | None
    target_type: str
    building_name: str | None
    building_id: str | None
    unit: int | None
    slot_number: str | None = None  # 指示牌上的显示号，保留前导零，与 SDK 物体 ID 无关
    entrance_direction: str | None = None  # 仅限唯一完整楼名后明确给出的东、西、南、北

    def text_fields(self) -> dict[str, str]:
        return {
            key: getattr(self, key)
            for key in ("ocr_text", "time_phrase", "location_phrase", "action_phrase")
        }

    def to_vla(self):
        """仅构建 SDK 接收的文本输出，不连接平台，不填违规检测字段。"""
        from metacar import VLAExtensionOutput, VLATextOutput

        return VLAExtensionOutput(text_info=VLATextOutput(**self.text_fields()))


def _unit_number(token: str) -> int | None:
    token = token.replace("两", "二").replace("〇", "零")
    if token.isdigit():
        return int(token)
    digits = "零一二三四五六七八九"
    if len(token) == 1 and token in digits:
        return digits.index(token)
    if re.fullmatch("[一二三四五六七八九]?十[一二三四五六七八九]?", token):
        a, b = token.split("十")
        return digits.index(a or "一") * 10 + digits.index(b or "零")
    return None


def _key(value: str) -> str:
    return re.sub(r"\s+", "", normalize("NFKC", value)).upper()


def _match_building(location: str, buildings, *, parking=False):
    """停车任务要求完整楼名。住宅入口允许唯一候选的楼名前缀差一字。"""
    candidates = []
    token = _BUILDING.search(location)
    for row in buildings:
        b = row if isinstance(row, dict) else {"name": row.name, "id": row.id}
        name = _key(b["name"])
        if not name:
            continue
        label = _BUILDING.search(name)
        if token and label and token.group(1) != label.group(1):
            continue
        if location.startswith(name):
            # 园区停车要求完整楼名，避免把“综合办公大楼-10”匹配成“-1”。
            suffix = location[len(name) :]
            if parking and not (_PARKING_SUFFIX.match(suffix) or _SLOT.match(suffix)):
                continue
            rank = (0, -len(name))
        elif parking:
            continue
        elif token and label and token.group() == label.group():
            prefix = location[: token.start()]
            expected = name[: label.start()]
            if not prefix:
                rank = (1, 0)
            elif (
                len(prefix) == len(expected)
                and len(prefix) >= 3
                and sum(a != other for a, other in zip(prefix, expected)) == 1
            ):
                rank = (2, 0)
            else:
                continue
        else:
            continue
        candidates.append((rank, b))
    if not candidates:
        return None, None
    best = min(rank for rank, _ in candidates)
    matches = [b for rank, b in candidates if rank == best]
    if len(matches) != 1:
        return None, None
    return matches[0]["name"], str(matches[0]["id"])


def parse_instruction(text: str, buildings=()) -> Instruction:
    """拆分一条完整指令。残句、空目标和不完整的限速从句均不补猜。"""
    original = "".join(line.strip() for line in text.splitlines())
    compact = re.sub(r"\s+", "", original)
    match = _PREFIX.match(compact)
    if not match or float(match["seconds"]) <= 0:
        raise ValueError("缺少有效时限或任务动词")
    rest = compact[match.end() :]
    boundary = _CLAUSE.search(rest)
    dest = rest[: boundary.start()] if boundary else rest
    tail = rest[len(dest) :]
    dest = dest.rstrip("。.")
    # “到达…门口停车”与“找到空的停车位停车”中，末尾停车归入行为。
    park = _PARK.search(dest)
    action = match["verb"]
    if park:
        dest = dest[: park.start()]
        action += "并" + park.group(1)
    loc_key = _key(dest)
    gate = _GATE.search(loc_key)
    if not gate and not re.search(r"门口|入口|车位|停车场|停车区|栋|幢|号楼|单元", dest):
        raise ValueError("地点不完整")
    if (
        re.search(
            r"(?:栋|号楼|单元|车位|门口|入口|\d号?|[东西南北][侧面边]?大?门)(?:或|和|与|、|以及)",
            dest,
        )
        or re.search(r"[东西南北][侧面边]?(?:或|和|与|、|以及)[东西南北]", dest)
        or len(_BUILDING.findall(loc_key)) > 1
    ):
        raise ValueError("多个目标，需重新读牌")
    speed = None
    if tail:
        speed_match = _LIMIT.search(tail)
        if not speed_match or not re.search(r"限速|时速|车速|速度|超过|超出|高于|小于|不超", tail):
            raise ValueError("限速从句不完整")
        if tail[speed_match.end() :].strip("。.!！") or float(speed_match[1]) <= 0:
            raise ValueError("限速数值或尾部文字无效")
        speed = float(speed_match[1])
    parking = "车位" in loc_key or loc_key.endswith(("停车区", "停车场"))
    building_name, building_id = _match_building(loc_key, buildings, parking=parking)
    slot = None
    direction = None
    unit = _UNIT.search(loc_key)
    if parking:
        # 先去掉楼名，避免把楼名中的数字或误读为“O1”的尾数当成车位号。
        suffix = loc_key[len(_key(building_name)) :] if building_name else loc_key
        slot = _SLOT.search(suffix)
        target = (
            "empty_slot"
            if not slot and re.search("空的|空闲|空车位|空停车位|可用", suffix)
            else "assigned_slot"
        )
    else:
        target = "entrance"
        if gate and building_name and not unit:
            # 必须完整匹配“楼名 + 方位入口”，住宅的模糊匹配和楼名自带的方位均不算。
            name = _key(building_name)
            if loc_key[: gate.start()] == name:
                direction = gate[1]
            elif not loc_key.startswith(name) or gate.start() > len(name):
                building_name = building_id = None
    return Instruction(
        original,
        match["time"],
        dest,
        action + tail,
        float(match["seconds"]),
        speed,
        target,
        building_name,
        building_id,
        _unit_number(unit[1]) if unit else None,
        slot[1] if slot else None,
        direction,
    )
