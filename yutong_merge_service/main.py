import asyncio
import json
import logging
import logging.config
import re
import threading

from collections import OrderedDict, defaultdict, deque
from queue import Full, Queue
from pymodbus.client.sync import ModbusTcpClient
from copy import deepcopy
from datetime import datetime, timedelta
from time import mktime
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4
import time
import os
from dateutil.parser import parse as date_parse
from database import DataBase

from aiohttp import ClientSession, client_exceptions
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, StreamingResponse
from sqlalchemy import create_engine
from sqlalchemy import update as db_update
from sqlalchemy.orm import scoped_session, sessionmaker

import models
import schemas
import context_menu

from datetime import datetime, timedelta


# 定义日志配置字典
LOGGING_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "handlers": {
        "uvicorn_rotating_file": {
            "class": "logging.handlers.RotatingFileHandler",
            "filename": "uvicorn.log",
            "maxBytes": 1024 * 1000000,  
            "backupCount": 3,  
            "formatter": "standard",
        }
    },
    "formatters": {
        "standard": {
            "format": "%(asctime)s.%(msecs)03d [%(levelname)s] %(filename)s:%(lineno)d-%(funcName)s() %(name)s: %(message)s",
            "datefmt": "%Y-%m-%d %H:%M:%S",
        }
    },
    "loggers": {
        "uvicorn": {
            "handlers": ["uvicorn_rotating_file"],
            "level": "INFO",
            "propagate": True,
        }
    }
}

# 应用日志配置
logging.config.dictConfig(LOGGING_CONFIG)
logger = logging.getLogger('uvicorn')

SCHEDULE_TASK = None
BLANK_IMG = Path('no_signal.webp').read_bytes()
app = FastAPI()

CONFIGURATION = json.loads(Path('configuration.json').read_text())
camera_layout = CONFIGURATION['UISetting']['common']['computerToCamera']
# PC_COUNT 只限制连接列表，IPC 编号仍按全线配置。
pc_count = CONFIGURATION.get('PC_COUNT', -1)
if type(pc_count) is not int or (pc_count != -1 and pc_count < 1):
    raise ValueError("PC_COUNT must be -1 or a positive integer")
configured_ips = {
    i: ip.strip()
    for i in range(len(camera_layout))
    if (ip := CONFIGURATION.get(f'PC{i}_IP')) and isinstance(ip, str) and ip.strip()
}
active_ipc_ids = list(configured_ips)
if pc_count != -1:
    active_ipc_ids = active_ipc_ids[:pc_count]
if not active_ipc_ids:
    raise ValueError("At least one PC IP must be configured")
ipc_conf = {
    f'ipc-{i}': {'host': f'http://{configured_ips[i]}:8080'}
    for i in active_ipc_ids
}
CUR_IPC_ID = 1 if 1 in active_ipc_ids else active_ipc_ids[0]
CURRENT_IPC = f'ipc-{CUR_IPC_ID}'
PC_DEFECT_NUM = CONFIGURATION['UISetting']['common']['defectNumber']

CAMERAS_MAPPING = {
    camera: {'ipc': f'ipc-{ipc_index}', 'index': board_id}
    for ipc_index, cameras in enumerate(CONFIGURATION['UISetting']['common']['computerToCamera'])
    for board_id, camera in enumerate(cameras)
}
TM_pattern = re.compile(r'TM\d+-\d+.\d+')
#定义plc连接
ClientPlc=ModbusTcpClient(CONFIGURATION.get("PLC_IP"),port=502)
PLC_IO_LOCK = threading.Lock()
lock=threading.RLock()

def plc_read_register(address: int):
    """在 PLC 连接锁内读取单个保持寄存器。"""
    with PLC_IO_LOCK:
        if not ClientPlc.connect():
            raise RuntimeError("PLC connect failed")
        return ClientPlc.read_holding_registers(int(address), 1)

def plc_write_register(address: int, value: int):
    """在 PLC 连接锁内写入单个保持寄存器。"""
    with PLC_IO_LOCK:
        if not ClientPlc.connect():
            raise RuntimeError("PLC connect failed")
        return ClientPlc.write_register(int(address), int(value))
recent_prod_status_list = list()
recent_prod_id_list = list()
QRcodeDict = OrderedDict()
QRcodeHandDict = OrderedDict()
MESProductData = OrderedDict()
defectInformationsDict = OrderedDict()
BOARD_APP_TO_LOGIC = CONFIGURATION['BOARD_APP_TO_LOGIC']
LOGIC_CAPTURE_COUNTS = CONFIGURATION['LOGIC_CAPTURE_COUNTS']
# 前置 IPC 提供必检面，机器人 IPC 按物理相机顺序对应左右手。
PRECHECK_IPC, ROBOT_IPC = 0, 1
ROBOT_HANDS = ('left', 'right')
ROBOT_OPTIONAL_SURFACES = ('edge', 'short')
if not len(BOARD_APP_TO_LOGIC) == len(LOGIC_CAPTURE_COUNTS) == len(camera_layout) == ROBOT_IPC + 1:
    raise ValueError("BOARD_APP_TO_LOGIC and LOGIC_CAPTURE_COUNTS must match the IPC layout")
for ipc_index, (boards, counts, cameras) in enumerate(zip(BOARD_APP_TO_LOGIC, LOGIC_CAPTURE_COUNTS, camera_layout)):
    if not boards or len(boards) != len(cameras) or any(not isinstance(ids, list) or not ids for ids in boards):
        raise ValueError(f"Invalid BOARD_APP_TO_LOGIC for IPC {ipc_index + 1}")
    logic_ids = [logic_id for ids in boards for logic_id in ids]
    if (any(type(logic_id) is not int for logic_id in logic_ids) or sorted(logic_ids) != list(range(len(counts))) or
            any(type(count) is not int or count < 1 for count in counts)):
        raise ValueError(f"Invalid logic IDs or capture counts for IPC {ipc_index + 1}")
IS_BAN_LOGIC_STATION_TRIGGER = CONFIGURATION.get(
    'IS_BAN_LOGIC_STATION_TRIGGER', [[False] * len(counts) for counts in LOGIC_CAPTURE_COUNTS]
)
if (
    not isinstance(IS_BAN_LOGIC_STATION_TRIGGER, list)
    or len(IS_BAN_LOGIC_STATION_TRIGGER) != len(LOGIC_CAPTURE_COUNTS)
    or any(
        not isinstance(bans, list) or len(bans) != len(counts) or any(type(ban) is not bool for ban in bans)
        for bans, counts in zip(IS_BAN_LOGIC_STATION_TRIGGER, LOGIC_CAPTURE_COUNTS)
    )
):
    raise ValueError("IS_BAN_LOGIC_STATION_TRIGGER must match LOGIC_CAPTURE_COUNTS and contain booleans")
DISABLED_LOGIC_SOURCES = {
    (ipc_index, logic_id)
    for ipc_index, bans in enumerate(IS_BAN_LOGIC_STATION_TRIGGER)
    for logic_id, disabled in enumerate(bans)
    if disabled
}
robot_boards = BOARD_APP_TO_LOGIC[ROBOT_IPC]
if (len(robot_boards) != len(ROBOT_HANDS) or
        any(len(ids) > 1 + len(ROBOT_OPTIONAL_SURFACES) for ids in robot_boards) or
        len(CONFIGURATION['ROBOT_LOGIC_TO_SURFACE']) != len(LOGIC_CAPTURE_COUNTS[ROBOT_IPC])):
    raise ValueError("Robot layout must match the PLC hand and face protocol")
PRECHECK_SOURCES = {(PRECHECK_IPC, logic_id) for ids in BOARD_APP_TO_LOGIC[PRECHECK_IPC] for logic_id in ids}
IS_CHECK_SCAN_PLAN_SOURCE = CONFIGURATION.get('IS_CHECK_SCAN_PLAN_SOURCE', False)
product_result_states = OrderedDict()
pending_hand_requests = {}
last_logged_wait = {}
CUR_PRODUCTCOUNT_ID = -1
# 每侧的 Modbus 地址和扫码配置集中声明，缺失时启动报错。
HAND_CONFIG = {
    hand: {
        'required_source': (ROBOT_IPC, logic_ids[0]),
        'optional_sources': dict(zip(ROBOT_OPTIONAL_SURFACES, ((ROBOT_IPC, logic_id) for logic_id in logic_ids[1:]))),
        'scan_enabled': CONFIGURATION[f'IS_{side}_NEED_QR_SCAN'],
        'scan_host': CONFIGURATION[f'QR_{side}_HOST'],
        'scan_port': CONFIGURATION[f'QR_{side}_PORT'],
        'scan_product_addr': CONFIGURATION[f'QR_{side}_PRODUCTCOUNT_ADDRESS'],
        'scan_trigger_addr': CONFIGURATION[f'QR_{side}_TRIGGER_REGISTER_ADDRESS'],
        'request_addr': CONFIGURATION[f'PLC_{side}_REQ_ADDR'],
        'result_addr': CONFIGURATION[f'PLC_{side}_RESULT_ADDR'],
        'edge_addr': CONFIGURATION[f'{side}_EDGE_ENABLE_ADDRESS'],
        'short_addr': CONFIGURATION[f'{side}_SHORT_ENABLE_ADDRESS'],
    }
    for hand, logic_ids in zip(ROBOT_HANDS, robot_boards)
    for side in (hand.upper(),)
}
QR_PLC_READ_MAX_RETRIES = max(
    int(CONFIGURATION.get("QR_PLC_READ_MAX_RETRIES", 5)),
    1
)
QR_PLC_READ_RETRY_INTERVAL_SECONDS = max(
    float(CONFIGURATION.get("QR_PLC_READ_RETRY_INTERVAL_SECONDS", 0.05)),
    0
)
QR_SOCKET_RECV_TIMEOUT_SECONDS = max(
    float(CONFIGURATION.get("QR_SOCKET_RECV_TIMEOUT_SECONDS", 3)),
    0.1
)


def result_source(ipc_index: int, board_id: int, logic_id: int) -> tuple:
    """校验 IPC、物理相机和逻辑面归属，返回结果键的 IPC 与逻辑面部分。"""
    if 0 <= ipc_index < len(BOARD_APP_TO_LOGIC):
        boards = BOARD_APP_TO_LOGIC[ipc_index]
        if 0 <= board_id < len(boards) and logic_id in boards[board_id]:
            return ipc_index, logic_id
    raise ValueError(f"Invalid source: IPC {ipc_index + 1}, board {board_id}, logicId {logic_id}")


def product_key(value: str) -> str:
    """校验 PLC 产品号，并把数字和带前导零的字符串统一成同一个键。"""
    number = int(value)
    if number <= 0:
        raise ValueError(f"Invalid product count: {value}")
    return str(number)


def get_product_result_state(productcount: str) -> dict:
    """在结果锁内取得或创建产品状态，初始计划包含 IPC1 的必检面。"""
    return product_result_states.setdefault(productcount, {
        'expected': PRECHECK_SOURCES.copy(),
        'final': {},
        'written': False,
        'surface_writes': None,
        'scan_acknowledged': False,
    })


def read_scan_product(hand: str) -> Optional[str]:
    """读取当前扫码工位产品号。PLC 在触发清零前保持该产品号。"""
    hand_config = HAND_CONFIG[hand]
    with PLC_IO_LOCK:
        if not ClientPlc.connect():
            raise RuntimeError(f"PLC {hand} scan station connect failed")
        trigger = ClientPlc.read_holding_registers(hand_config['scan_trigger_addr'], 1)
        if trigger.isError():
            raise RuntimeError(f"PLC {hand} scan trigger read failed: {trigger}")
        if trigger.registers[0] == 0:
            return None
        response = ClientPlc.read_holding_registers(hand_config['scan_product_addr'], 1)
        if response.isError():
            raise RuntimeError(f"PLC {hand} scan product read failed: {response}")
    product_number = response.registers[0]
    # 开机或清机时产品号可能为 0，保留触发并等待下一轮。
    if product_number == 0:
        return None
    return product_key(product_number)


def poll_scan_station(hand: str) -> None:
    """在扫码工位建立产品计划，下发启用且应检的可选面，再确认该工位触发。"""
    hand_config = HAND_CONFIG[hand]
    productcount = read_scan_product(hand)
    if productcount is None:
        return

    with lock:
        state = get_product_result_state(productcount)
        if state['scan_acknowledged']:
            if hand_config['scan_enabled']:
                return
            # 上次握手已清零，本次非零触发需要重新下发全检指令。
            state['scan_acknowledged'] = False
            state['surface_writes'] = None
        if state['surface_writes'] is None:
            if hand_config['scan_enabled']:
                mes_data = MESProductData.get(productcount, {})
                requirements = mes_data.get('required_surfaces', {})
                if (mes_data.get('hand') != hand or not isinstance(requirements, dict) or not all(
                    isinstance(requirements.get(surface), bool) for surface in hand_config['optional_sources']
                )):
                    return
            else:
                requirements = dict.fromkeys(ROBOT_OPTIONAL_SURFACES, True)

            # 保留必选面的来源用于判断计划手别，合并时统一排除禁用工位。
            robot_sources = {hand_config['required_source']}
            surface_writes = {}
            for surface in ROBOT_OPTIONAL_SURFACES:
                source = hand_config['optional_sources'].get(surface)
                enabled = source is not None and source not in DISABLED_LOGIC_SOURCES and requirements[surface]
                surface_writes[hand_config[f'{surface}_addr']] = int(enabled)
                if enabled:
                    robot_sources.add(source)

            # PLC 可能在写入后立即触发，先登记当前计划。
            if IS_CHECK_SCAN_PLAN_SOURCE:
                unexpected = {frame[:2] for frame in state['final'] if frame[0] == ROBOT_IPC} - robot_sources
                if unexpected:
                    raise ValueError(f"Product {productcount} has results outside scan plan: {unexpected}")
            state['expected'] = PRECHECK_SOURCES | robot_sources
            state['surface_writes'] = surface_writes
            logger.info("[DEBUG PLC] Inspection plan hand=%s productcount=%s robot_logic_ids=%s optional_writes=%s",
                        hand, productcount, sorted(logic_id for _, logic_id in robot_sources - DISABLED_LOGIC_SOURCES),
                        surface_writes)
        elif hand_config['required_source'] not in state['expected']:
            if IS_CHECK_SCAN_PLAN_SOURCE:
                raise ValueError(f"Product {productcount} scan plan belongs to another robot module")
            # 未确认的写入仍由原触发侧重试，不能用它确认另一侧的 PLC 触发。
            return

        # 单个轮询线程下发指令。只重试尚未确认的写入，防止重新置位 PLC 已消费的指令。
        pending_writes = tuple(state['surface_writes'].items())

    for address, value in pending_writes:
        response = plc_write_register(address, value)
        if response.isError():
            raise RuntimeError(f"PLC optional surface write failed at {address}: {response}")
        with lock:
            del state['surface_writes'][address]

    address = HAND_CONFIG[hand]['scan_trigger_addr']
    response = plc_write_register(address, 0)
    if response.isError():
        raise RuntimeError(f"PLC scan trigger clear failed at {address}: {response}")
    with lock:
        state['scan_acknowledged'] = True


def accept_hand_request(hand: str) -> None:
    """读取并确认一只手的 PLC 合并请求，把产品号交给后续回写处理。"""
    address = HAND_CONFIG[hand]['request_addr']
    response = plc_read_register(address)
    if response.isError():
        raise RuntimeError(f"PLC read failed at {address}: {response}")
    if not response.registers[0]:
        return

    productcount = product_key(response.registers[0])
    with lock:
        pending_hand_requests[hand] = productcount
        state = product_result_states.get(productcount)
        received = len(state['final']) if state is not None else 0
    logger.info("[DEBUG PLC] PLC merge request hand=%s productcount=%s request_address=D%s received_frames=%s",
                hand, productcount, address, received)
    # 先保留请求，收到最后一个检测结果后仍可按原产品号回写。
    response = plc_write_register(address, 0)
    if response.isError():
        raise RuntimeError(f"PLC request clear failed at {address}: {response}")


def write_ready_hand_result(hand: str) -> None:
    """按请求的产品号收齐应检帧后回写 PLC，并保存一次结果追踪记录。"""
    global CUR_PRODUCTCOUNT_ID
    with lock:
        productcount = pending_hand_requests.get(hand)
        if productcount is None:
            return
        hand_config = HAND_CONFIG[hand]
        state = get_product_result_state(productcount)
        scan_enabled = hand_config['scan_enabled']
        expected_sources = state['expected']
        has_plan_for_hand = hand_config['required_source'] in expected_sources
        if scan_enabled and state['scan_acknowledged'] and not has_plan_for_hand and IS_CHECK_SCAN_PLAN_SOURCE:
            logger.error("PLC %s requested product %s from another robot module", hand, productcount)
            del pending_hand_requests[hand]
            last_logged_wait.pop(hand, None)
            return
        # 扫码回写需要当前手的应检范围，来源检查开关只控制是否拒绝请求。
        if scan_enabled and not (state['scan_acknowledged'] and has_plan_for_hand):
            wait = (productcount, None)
            if last_logged_wait.get(hand) != wait:
                last_logged_wait[hand] = wait
                logger.info("[DEBUG PLC] Waiting for inspection plan acknowledgment hand=%s productcount=%s",
                            hand, productcount)
            return
        if not scan_enabled:
            # 无扫码时按请求手的布局确定候选工位。
            expected_sources = PRECHECK_SOURCES | {
                hand_config['required_source'], *hand_config['optional_sources'].values()
            }
        # 禁用的逻辑工位不参与等待和判定，其余按配置展开帧序。
        expected_frames = {
            (ipc, logic_id, capture)
            for ipc, logic_id in expected_sources - DISABLED_LOGIC_SOURCES
            for capture in range(1, LOGIC_CAPTURE_COUNTS[ipc][logic_id] + 1)
        }
        missing = expected_frames.difference(state['final'])
        if missing:
            wait = (productcount, missing)
            if last_logged_wait.get(hand) != wait:
                last_logged_wait[hand] = wait
                logger.info("[DEBUG PLC] Waiting for frames hand=%s productcount=%s received=%s/%s "
                            "missing_frames(ipc,logicId,frame)=%s",
                            hand, productcount, len(expected_frames) - len(missing), len(expected_frames),
                            [(ipc + 1, logic_id, capture) for ipc, logic_id, capture in sorted(missing)])
            return
        ok_bool = bool(expected_frames) and all(state['final'][frame] == 1 for frame in expected_frames)

    result_value = 1 if ok_bool else 2
    message = (int(productcount) << 2) | result_value
    address = HAND_CONFIG[hand]['result_addr']
    if not 0 <= message <= 0xFFFFFFFF:
        raise ValueError(f"PLC result exceeds 32 bits: productcount={productcount} value={message}")
    # 按低字在起始 D 地址、高字在下一地址写入。
    words = [message & 0xFFFF, message >> 16]
    logger.info("[DEBUG PLC] Writing PLC result hand=%s productcount=%s address=D%s result=%s "
                "value=%s words=%s frames=%s", hand, productcount, address,
                'OK' if ok_bool else 'NG', message, words, len(expected_frames))
    with PLC_IO_LOCK:
        if not ClientPlc.connect():
            raise RuntimeError("PLC connect failed")
        response = ClientPlc.write_registers(address, words)
    if response.isError():
        # 保留待回写请求，下轮重新尝试写同一产品的结果。
        raise RuntimeError(f"PLC {hand} result write failed at {address}: {response}")
    logger.info("[DEBUG PLC] PLC result written hand=%s productcount=%s address=D%s value=%s",
                hand, productcount, address, message)
    with lock:
        del pending_hand_requests[hand]
        last_logged_wait.pop(hand, None)
        if state['written']:
            return
        state['written'] = True
        CUR_PRODUCTCOUNT_ID = max(CUR_PRODUCTCOUNT_ID, int(productcount))
        write_time = datetime.now()
        recent_prod_status_list.append(int(ok_bool))
        recent_prod_id_list.append(productcount)
        limit = int(CONFIGURATION['recent_prod_count'])
        if len(recent_prod_id_list) > limit:
            recent_prod_status_list.pop(0)
            recent_prod_id_list.pop(0)
        record = {
            'recordKey': uuid4().hex,
            'productcountID': productcount,
            'qrcode': QRcodeDict.pop(productcount, None),
            'datetime': write_time,
            'defects': defectInformationsDict.pop(productcount, None),
            'okBool': ok_bool,
            'finalResult': 'OK' if ok_bool else 'NG',
            'mergeMsg': message,
            'plcWriteSuccess': True,
            'plcWriteTime': write_time,
        }
        QRcodeHandDict.pop(productcount, None)
        MESProductData.pop(productcount, None)
    enqueue_defect_information_record(record, 'plc_write_success')
    mark_defect_record_instance_completed(
        productcount, record['recordKey'], write_time, is_ng=not ok_bool
    )


def plc_result_request_worker() -> None:
    """轮询扫码和左右合并请求，将每次 PLC 交换的异常记录到日志。"""
    while True:
        for hand in HAND_CONFIG:
            try:
                poll_scan_station(hand)
            except Exception:
                logger.exception("PLC %s scan station exchange failed", hand)
            try:
                accept_hand_request(hand)
                write_ready_hand_result(hand)
            except Exception:
                logger.exception("PLC %s result exchange failed", hand)
        time.sleep(0.05)


for hand, hand_config in HAND_CONFIG.items():
    for field, address in hand_config.items():
        if field.endswith('_addr') and (type(address) is not int or address < 0):
            raise ValueError(f"Invalid PLC address for {hand}: {field}={address}")


DEFECT_RECORD_DB = DataBase()
if not DEFECT_RECORD_DB.init_defect_information_table():
    logger.error(f"Init defect information table failed: {DEFECT_RECORD_DB.get_last_error()}")
DEFECT_RECORD_QUEUE = Queue(maxsize=int(CONFIGURATION.get("DEFECT_RECORD_QUEUE_SIZE", 10000)))
DEFECT_RECORD_MATCH_WINDOW_SECONDS = max(
    float(CONFIGURATION.get("DEFECT_RECORD_MATCH_WINDOW_SECONDS", 30)),
    0
)
DEFECT_RECORD_ACTIVE_CACHE_SIZE = 1000
DEFECT_RECORD_IDENTITY_LOCK = threading.Lock()
DEFECT_RECORD_ACTIVE_IDENTITIES = OrderedDict()
DEFECT_RECORD_COMPLETED_INSTANCES = OrderedDict()
DEFECT_RECORD_PENDING_ELIMINATIONS = defaultdict(deque)
DEFECT_RECORD_PENDING_NOT_BEFORE = None

def get_defect_record_event_time(data: Dict[str, Any]) -> datetime:
    value = (
        data.get('eventTime') or data.get('plcWriteTime') or data.get('datetime')
        or data.get('plcEliminateTime') or data.get('rejectDatetime')
    )
    if isinstance(value, datetime):
        return value.replace(tzinfo=None)
    if value:
        try:
            return date_parse(str(value)).replace(tzinfo=None)
        except (TypeError, ValueError, OverflowError):
            pass
    return datetime.now()

def reset_defect_record_identity_cache(start_new_cycle: bool = True):
    global DEFECT_RECORD_PENDING_NOT_BEFORE
    with DEFECT_RECORD_IDENTITY_LOCK:
        DEFECT_RECORD_ACTIVE_IDENTITIES.clear()
        DEFECT_RECORD_COMPLETED_INSTANCES.clear()
        DEFECT_RECORD_PENDING_ELIMINATIONS.clear()
        if start_new_cycle:
            DEFECT_RECORD_PENDING_NOT_BEFORE = datetime.now()


def mark_defect_record_instance_completed(
        productcount_id: str,
        record_key: str,
        completed_at: datetime,
        is_ng: bool
    ):
    productcount_id = str(productcount_id)
    with DEFECT_RECORD_IDENTITY_LOCK:
        DEFECT_RECORD_COMPLETED_INSTANCES[productcount_id] = {
            'record_key': record_key,
            'completed_at': completed_at,
        }
        DEFECT_RECORD_COMPLETED_INSTANCES.move_to_end(productcount_id)
        while len(DEFECT_RECORD_COMPLETED_INSTANCES) > DEFECT_RECORD_ACTIVE_CACHE_SIZE:
            DEFECT_RECORD_COMPLETED_INSTANCES.popitem(last=False)
        if is_ng:
            DEFECT_RECORD_PENDING_ELIMINATIONS[productcount_id].append(record_key)


def get_pending_elimination_record_key(productcount_id: str) -> Optional[str]:
    productcount_id = str(productcount_id)
    with DEFECT_RECORD_IDENTITY_LOCK:
        pending_keys = DEFECT_RECORD_PENDING_ELIMINATIONS.get(productcount_id)
        if pending_keys:
            return pending_keys[0]
        not_before = DEFECT_RECORD_PENDING_NOT_BEFORE
    return DEFECT_RECORD_DB.get_oldest_pending_elimination_record_key(
        productcount_id,
        not_before=not_before
    )


def consume_pending_elimination_record_key(
        productcount_id: str,
        record_key: str
    ):
    productcount_id = str(productcount_id)
    with DEFECT_RECORD_IDENTITY_LOCK:
        pending_keys = DEFECT_RECORD_PENDING_ELIMINATIONS.get(productcount_id)
        if not pending_keys:
            return
        if pending_keys[0] == record_key:
            pending_keys.popleft()
        else:
            try:
                pending_keys.remove(record_key)
            except ValueError:
                return
        if not pending_keys:
            DEFECT_RECORD_PENDING_ELIMINATIONS.pop(productcount_id, None)


def create_unmatched_elimination_record_key(productcount_id: str) -> str:
    productcount_id = str(productcount_id)
    with DEFECT_RECORD_IDENTITY_LOCK:
        pending_keys = DEFECT_RECORD_PENDING_ELIMINATIONS[productcount_id]
        if pending_keys:
            return pending_keys[0]
        record_key = uuid4().hex
        pending_keys.append(record_key)
        return record_key

def attach_defect_record_identity(
        data: Dict[str, Any],
        source: str = ''
    ) -> Dict[str, Any]:
    snapshot = deepcopy(data)
    productcount_id = str(
        snapshot.get('productcountID') or snapshot.get('productcoutID') or ''
    )
    if productcount_id in ('', '0', '-1'):
        return snapshot

    event_time = get_defect_record_event_time(snapshot)
    explicit_record_key = str(snapshot.get('recordKey') or '')
    if explicit_record_key:
        snapshot['recordKey'] = explicit_record_key
        snapshot['eventTime'] = event_time
        return snapshot

    force_new_record = bool(snapshot.pop('forceNewRecord', False))
    with DEFECT_RECORD_IDENTITY_LOCK:
        active_identity = DEFECT_RECORD_ACTIVE_IDENTITIES.get(productcount_id)
        start_new_record = force_new_record or active_identity is None

        if source == 'plc_write_success' and active_identity and not force_new_record:
            first_result_time = (
                active_identity.get('first_result_time')
                or active_identity['first_event_time']
            )
            elapsed_seconds = abs((event_time - first_result_time).total_seconds())
            start_new_record = elapsed_seconds >= DEFECT_RECORD_MATCH_WINDOW_SECONDS

        if start_new_record:
            active_identity = {
                'record_key': uuid4().hex,
                'first_event_time': event_time,
                'first_result_time': (
                    event_time if source == 'plc_write_success' else None
                ),
            }
            DEFECT_RECORD_ACTIVE_IDENTITIES[productcount_id] = active_identity
        elif source == 'plc_write_success' and not active_identity.get('first_result_time'):
            active_identity['first_result_time'] = event_time

        DEFECT_RECORD_ACTIVE_IDENTITIES.move_to_end(productcount_id)
        while len(DEFECT_RECORD_ACTIVE_IDENTITIES) > DEFECT_RECORD_ACTIVE_CACHE_SIZE:
            DEFECT_RECORD_ACTIVE_IDENTITIES.popitem(last=False)

        snapshot['recordKey'] = active_identity['record_key']
        snapshot['eventTime'] = event_time
    return snapshot

def enqueue_defect_information_record(
        data: Dict[str, Any],
        source: str = ''
    ) -> Optional[str]:
    snapshot = attach_defect_record_identity(data, source)
    record_key = snapshot.get('recordKey')
    try:
        DEFECT_RECORD_QUEUE.put_nowait(snapshot)
        return record_key
    except Full:
        logger.error(
            f"Defect record queue full, drop db record. source:{source}, data:{data}"
        )
        return None

def defect_record_db_worker():
    while True:
        data = DEFECT_RECORD_QUEUE.get()
        try:
            if not DEFECT_RECORD_DB.save_defect_information_record(data):
                logger.error(
                    f"Async save defect information to db failed!, "
                    f"data:{data}, error:{DEFECT_RECORD_DB.get_last_error()}"
                )
        except Exception as e:
            logger.exception(
                f"Async save defect information to db exception!, data:{data}, catch:{e}"
            )
        finally:
            DEFECT_RECORD_QUEUE.task_done()

def get_real_boardId(camId, boarddict):
    for key, value in boarddict.items():
        if camId in value:
            return key
    return -1

async def GET(url: str, session: ClientSession, time:int=2):
    try:
        async with session.get(url, timeout=time) as response:
            return await response.json(content_type=None)
    except client_exceptions.ClientConnectionError:
        raise HTTPException(400, 'Bad Request')
    except asyncio.exceptions.TimeoutError:
        raise HTTPException(400, 'Bad Request')
    except json.decoder.JSONDecodeError:
        return await response.text()

async def POST(url: str, data:dict, session: ClientSession, time:int=2):
    try:
        async with session.post(url, data=json.dumps(data), timeout=time) as response:
            return await response.json(content_type=None)
    except client_exceptions.ClientConnectionError:
        raise HTTPException(400, 'Bad Request')
    except asyncio.exceptions.TimeoutError:
        raise HTTPException(400, 'Bad Request')
    except json.decoder.JSONDecodeError:
        return await response.text()

async def get_content(path, timeout:int=2):

    urls = [ipc['host']+path for ipc in ipc_conf.values()]
    tasks = []
    async with ClientSession() as session:
        for url in urls:
            tasks.append(asyncio.create_task(GET(url, session, timeout)))
        results = await asyncio.gather(*tasks)
    return results

async def post_content(path, data, timeout:int=2):
    urls = [ipc['host']+path for ipc in ipc_conf.values()]
    tasks = []
    async with ClientSession() as session:
        for url in urls:
            tasks.append(asyncio.create_task(POST(url, data, session, timeout)))
        results = await asyncio.gather(*tasks)
    return results

async def custom_post_content(urls:list, data, timeout:int=2):
    tasks = []
    async with ClientSession() as session:
        for url in urls:
            tasks.append(asyncio.create_task(POST(url, data, session, timeout)))
        results = await asyncio.gather(*tasks)
    return results


def query_mes_for_product(qrcode: str, hand: str, productcount: str) -> Dict[str, Any]:
    """MES 查询占位：协议确定前保留原始输入，不假设请求或返回字段。"""
    return {
        'qrcode': qrcode,
        'hand': hand,
        'productcountID': str(productcount),
        'mesReady': False,
        'raw': None,
    }


@app.get('/get_pc_status')
async def get_pc_status():
    if PRECHECK_IPC not in active_ipc_ids:
        raise HTTPException(503, 'IPC1 is required for this endpoint')
    results = []
    urls = [ipc['host']+'/get_run_status' for ipc in ipc_conf.values()]
    async with ClientSession() as session:
        for url in urls:
            try:
                async with session.get(url, timeout=3) as response:
                    results.append(await response.json(content_type=None))
            except:
                results.append({'error':'band request'})
    status = [{"name":f'IPU{i}',"status":False 
               if result.get('error') else True}
               for i, result in enumerate(results)]
    ctx = []
    ctx += context_menu.context_menu_part_1
    for i, ipu in enumerate(status):
        ctx.append(
            {
                'label': ipu['name'],
                'submenu': [
                    {
                        'label':'启动',
                        'enabled': not ipu['status'],
                        'func': f"startIpu-{i}", 
                    },
                    {
                        'label':'关闭',
                        'enabled': ipu['status'],
                        'func': f"closeIpu-{i}", 
                    },
                    {
                        'label':'重启',
                        'enabled': ipu['status'],
                        'func': f"restartIpu-{i}", 
                    }
                ]
            }
        )
    ctx += context_menu.context_menu_part_2
    return {"pc_status":status, 'context_menu':ctx}

@app.post('/context_menu_func')
async def post_context_menu_func(
        context_menu_action: schemas.ContextMenuAction
    ):
    if context_menu_action.func.startswith(('startIpu-', 'closeIpu-', 'restartIpu-')):
        ipu = context_menu_action.func.rsplit('-', 1)[-1]
        if f'ipc-{ipu}' not in ipc_conf:
            raise HTTPException(404, 'IPC is not enabled')
    if PRECHECK_IPC not in active_ipc_ids:
        raise HTTPException(503, 'IPC1 is required for this endpoint')
    # for test only
    # ipc_conf = {
    #     'ipc-0': {
    #         'host':'http://192.168.1.224:8080',
    #     }
    # }
    # comment this ipc_conf when deploy
    is_mock = '' # use '' if not using mock
    results = []
    urls = [ipc['host']+'/get_run_status' for ipc in ipc_conf.values()]
    async with ClientSession() as session:
        for url in urls:
            try:
                async with session.get(url, timeout=3) as response:
                    results.append(await response.json(content_type=None))
            except:
                results.append({'error':'band request'})
    status = [{"name":f'IPU{i}',"status":False 
               if result.get('error') else True}
               for i, result in enumerate(results)]
    if context_menu_action.func == 'startAllApp':
        for ipc in ipc_conf:
            ipc_ip = ipc_conf[ipc]['host'].replace(':8080','').replace('http://','')
            start_cmd = 'DISPLAY=:0 nohup /opt/Seeking/aibox>/dev/null 2>&1 &'
            cmd = f'ssh seeking@{ipc_ip} "{start_cmd}"'
            os.system(cmd)
    elif context_menu_action.func == 'closeAllApp':
        for ipc in ipc_conf:
            ipc_ip = ipc_conf[ipc]['host'].replace(':8080','').replace('http://','')
            # kill_cmd = ("ps -ef|grep aibox|grep -v grep|"
            #             "awk '{print \$2}'|xargs sudo kill -9")
            kill_cmd = ('sudo killall -9 aibox')
            cmd = f'ssh seeking@{ipc_ip} "{kill_cmd}"'
            os.system(cmd)
    elif context_menu_action.func == 'restartAllApp':
        for ipc in ipc_conf:
            ipc_ip = ipc_conf[ipc]['host'].replace(':8080','').replace('http://','')
            # kill_cmd = ("ps -ef|grep aibox|grep -v grep|"
            #             "awk '{print \$2}'|xargs sudo kill -9")
            kill_cmd = ('sudo killall -9 aibox')
            start_cmd = 'DISPLAY=:0 nohup /opt/Seeking/aibox>/dev/null 2>&1 &'
            cmd = f'ssh seeking@{ipc_ip} "{kill_cmd}"'
            os.system(cmd)
            time.sleep(2)
            cmd = f'ssh seeking@{ipc_ip} "{start_cmd}"'
            os.system(cmd)
    elif context_menu_action.func.startswith('startIpu-'):
        # start_cmd = (f'cd /opt/app/;nohup /opt/app/xjserver -l4 {is_mock}'
        #             '>/dev/null 2>&1 &')
        start_cmd = ('/opt/bash/xj_server.sh')
        ipu_index = int(context_menu_action.func.split('-')[-1])
        ipc_ip = ipc_conf[f'ipc-{ipu_index}']['host'].replace(
            ':8080','').replace('http://','')
        cmd = f'ssh seeking@{ipc_ip} "{start_cmd}"'
        os.system(cmd)
        for i, st in enumerate(status):
            if i == ipu_index:
                status[i]['status'] = True
    elif context_menu_action.func.startswith('closeIpu-'):
        kill_cmd = ("ps -ef|grep xjserver|grep -v grep|"
                    "awk '{print \$2}'|xargs sudo kill -9")
        ipu_index = int(context_menu_action.func.split('-')[-1])
        ipc_ip = ipc_conf[f'ipc-{ipu_index}']['host'].replace(
            ':8080','').replace('http://','')
        cmd = f'ssh seeking@{ipc_ip} "{kill_cmd}"'
        os.system(cmd)
        for i, st in enumerate(status):
            if i == ipu_index:
                status[i]['status'] = False
    elif context_menu_action.func.startswith('restartIpu-'):
        kill_cmd = ("ps -ef|grep xjserver|grep -v grep|"
                    "awk '{print \$2}'|xargs sudo kill -9")
        # start_cmd = (f'cd /opt/app/;nohup /opt/app/xjserver -l4 {is_mock}'
        #             '>/dev/null 2>&1 &')
        start_cmd = ('/opt/bash/xj_server.sh')
        ipu_index = int(context_menu_action.func.split('-')[-1])
        ipc_ip = ipc_conf[f'ipc-{ipu_index}']['host'].replace(
            ':8080','').replace('http://','')
        cmd = f'ssh seeking@{ipc_ip} "{kill_cmd}"'
        os.system(cmd)
        time.sleep(5)
        cmd = f'ssh seeking@{ipc_ip} "{start_cmd}"'
        os.system(cmd)
        for i, st in enumerate(status):
            if i == ipu_index:
                status[i]['status'] = True
    elif context_menu_action.func == 'startAllIpu':
        for i, ipc in enumerate(ipc_conf):
            ipc_ip = ipc_conf[ipc]['host'].replace(':8080','').replace('http://','')
            # start_cmd = (f'cd /opt/app/;nohup /opt/app/xjserver -l4 {is_mock}'
            #             '>/dev/null 2>&1 &')
            start_cmd = ('/opt/bash/xj_server.sh')
            cmd = f'ssh seeking@{ipc_ip} "{start_cmd}"'
            os.system(cmd)
            status[i]['status'] = True
    elif context_menu_action.func == 'closeAllIpu':
        for i, ipc in enumerate(ipc_conf):
            ipc_ip = ipc_conf[ipc]['host'].replace(':8080','').replace('http://','')
            kill_cmd = ("ps -ef|grep xjserver|grep -v grep|"
                        "awk '{print \$2}'|xargs sudo kill -9")
            cmd = f'ssh seeking@{ipc_ip} "{kill_cmd}"'
            os.system(cmd)
            status[i]['status'] = False
    elif context_menu_action.func == 'restartAllIpu':
        for i, ipc in enumerate(ipc_conf):
            ipc_ip = ipc_conf[ipc]['host'].replace(':8080','').replace('http://','')
            kill_cmd = ("ps -ef|grep xjserver|grep -v grep|"
                        "awk '{print \$2}'|xargs sudo kill -9")
            # start_cmd = (f'cd /opt/app/;nohup /opt/app/xjserver -l4 {is_mock}'
            #             '>/dev/null 2>&1 &')
            start_cmd = ('/opt/bash/xj_server.sh')
            cmd = f'ssh root@{ipc_ip} "{kill_cmd}"'
            os.system(cmd)
            time.sleep(5)
            cmd = f'ssh root@{ipc_ip} "{start_cmd}"'
            os.system(cmd)
            status[i]['status'] = True
    elif context_menu_action.func == 'closeAllPc':
        for ipc in ipc_conf:
            if ipc != CURRENT_IPC:
                ipc_ip = ipc_conf[ipc]['host'].replace(':8080','').replace('http://','')
                cmd = f"ssh root@{ipc_ip} 'shutdown -h now'"
                os.system(cmd)
        time.sleep(5)
        ipc_ip = ipc_conf[CURRENT_IPC]['host'].replace(':8080','').replace('http://','')
        cmd = f"ssh root@{ipc_ip} 'shutdown -h now'"
        os.system(cmd)
    elif context_menu_action.func == 'restartAllPc':
        for ipc in ipc_conf:
            if ipc != CURRENT_IPC:
                ipc_ip = ipc_conf[ipc]['host'].replace(':8080','').replace('http://','')
                cmd = f"ssh root@{ipc_ip} 'reboot'"
                os.system(cmd)
        time.sleep(5)
        ipc_ip = ipc_conf[CURRENT_IPC]['host'].replace(':8080','').replace('http://','')
        cmd = f"ssh root@{ipc_ip} 'reboot'"
        os.system(cmd)
    ctx = [] 
    ctx += context_menu.context_menu_part_1
    for i, ipu in enumerate(status):
        ctx.append(
            {
                'label': ipu['name'],   # type: ignore
                'submenu': [            # type: ignore
                    {
                        'label':'启动',
                        'enabled': not ipu['status'],
                        'func': f"startIpu-{i}", 
                    },
                    {
                        'label':'关闭',
                        'enabled': ipu['status'],
                        'func': f"closeIpu-{i}", 
                    },
                    {
                        'label':'重启',
                        'enabled': ipu['status'],
                        'func': f"restartIpu-{i}", 
                    }
                ]
            }
        )
    ctx += context_menu.context_menu_part_2
    return {'context_menu':ctx}

@app.get("/ui_setting")
def get_ui_setting():
    return CONFIGURATION['UISetting']

@app.get('/cameras/{camera_id}/{times}/image')
async def get_image(
    camera_id:int,
    times: int,
    ):
    '''
    检测结果
    '''
    if CAMERAS_MAPPING.get(f'CAM{camera_id}') is None:
        return HTTPException(404, 'camera not found')
    if CAMERAS_MAPPING[f'CAM{camera_id}']['ipc'] not in ipc_conf:
        return Response(content=BLANK_IMG, media_type='image/webp')
    host:str = ipc_conf[CAMERAS_MAPPING[f'CAM{camera_id}']['ipc']]['host']
    host_camera_id = CAMERAS_MAPPING[f'CAM{camera_id}']['index']
    async with ClientSession() as session:
        try:
            async with session.get(
                f'{host}/cameras/{host_camera_id}/{times}/read_result_image',
                timeout=3
                ) as response:
                result = await response.read()
                if len(result) <= 38:
                    result = open("/opt/seeking.jpg", "rb").read()
                def iter_file():
                    yield result
        except client_exceptions.ClientConnectorError:
            raise HTTPException(404, 'connect error')
        except asyncio.exceptions.TimeoutError:
            raise HTTPException(400, 'connect error')
    return StreamingResponse(iter_file())

@app.get('/cameras/{camera_id}/{times}/image_test')
async def get_image_test(
    camera_id:int,
    times: int,
    ):
    '''
    检测结果
    '''
    if CAMERAS_MAPPING.get(f'CAM{camera_id}') is None:
        return HTTPException(404, 'camera not found')
    if CAMERAS_MAPPING[f'CAM{camera_id}']['ipc'] not in ipc_conf:
        return Response(content=BLANK_IMG, media_type='image/webp')
    host:str = ipc_conf[CAMERAS_MAPPING[f'CAM{camera_id}']['ipc']]['host']
    host_camera_id = CAMERAS_MAPPING[f'CAM{camera_id}']['index']
    fps = 10
    sleep_time = 1.0 / fps
    async def iter_file():
        async with ClientSession() as session:
            while True:
                try:
                    async with session.get(
                        f'{host}/cameras/{host_camera_id}/{times}/read_result_image',
                        timeout=3
                        ) as response:
                        result = await response.read()
                        yield (b"--frame\r\n"
                               b"Content-Type:image/jpeg\r\n\r\n"+result+b"\r\n")
                except client_exceptions.ClientConnectorError:
                    # raise HTTPException(404, 'connect error')
                    yield (b"--frame\r\n"
                            b"Content-Type:image/jpeg\r\n\r\n"+BLANK_IMG+b"\r\n")
                    await asyncio.sleep(1)
                except asyncio.exceptions.TimeoutError:
                    yield (b"--frame\r\n"
                            b"Content-Type:image/jpeg\r\n\r\n"+BLANK_IMG+b"\r\n")
                    await asyncio.sleep(1)
                await asyncio.sleep(sleep_time)
                
    return StreamingResponse(iter_file(), 
        media_type='multipart/x-mixed-replace;boundary=frame')

@app.get('/cameras/streams')
async def get_cameras_streams():
    html = '''
    <html>
        <head>
            <title>Cameras Streams</title>
        </head>
        <body>
            <h1>Hello Cameras Streams</h1>
            <img width=360 src="http://192.168.1.114:9011/cameras/5/1/image_test" />
            <img width=360 src="http://192.168.1.114:9011/cameras/5/2/image_test" />
            <img width=360 src="http://192.168.1.114:9011/cameras/6/1/image_test" />
            <img width=360 src="http://192.168.1.114:9011/cameras/6/2/image_test" />
            <img width=360 src="http://192.168.1.114:9012/cameras/7/1/image_test" />
            <img width=360 src="http://192.168.1.114:9012/cameras/8/1/image_test" />
            <img width=360 src="http://192.168.1.114:9012/cameras/9/1/image_test" />
            <img width=360 src="http://192.168.1.114:9012/cameras/10/1/image_test" />
            <img width=360 src="http://192.168.1.114:9013/cameras/11/1/image_test" />
            <img width=360 src="http://192.168.1.114:9013/cameras/12/1/image_test" />
            <img width=360 src="http://192.168.1.114:9013/cameras/12/2/image_test" />
            <img width=360 src="http://192.168.1.114:9013/cameras/13/1/image_test" />
            <img width=360 src="http://192.168.1.114:9014/cameras/13/2/image_test" />
            <img width=360 src="http://192.168.1.114:9014/cameras/14/1/image_test" />
            <img width=360 src="http://192.168.1.114:9014/cameras/14/2/image_test" />
            <img width=360 src="http://192.168.1.114:9014/cameras/15/1/image_test" />
            <img width=360 src="http://192.168.1.114:9015/cameras/15/2/image_test" />
        </body>
    </html>
'''
    '''
        <img width=360 src="/cameras/11/1/image_test" />
        <img width=360 src="/cameras/12/1/image_test" />
        <img width=360 src="/cameras/13/1/image_test" />
        <img width=360 src="/cameras/15/1/image_test" />
    '''
    return Response(content=html, media_type="text/html")

@app.get('/get_running_data')
async def get_running_data():
    '''
    检测计数
    '''
    results = await get_content('/current_result')
    max_total = max([eval(i['totalNum']) for i in results if i.get('totalNum')])
    max_defect = max([int(i['totalDefect']) for i in results if i.get('totalDefect')])
    return {
        'totalNum': max_total,
        'totalDefect': max_defect}

@app.get('/current_result')
async def get_current_result():
    '''
    检测计数
    '''
    # results = await get_content('/current_result')
    # max_total = max([int(eval(i['totalNum'])) for i in results if i.get('totalNum')])
    # ng_list =list(chain(*[i.get('ng_list') or [] for i in results]))
    # recent_prod_status_list = [0 if str(i) in ng_list
    #                            else 1 for i in 
    #                            range(max(max_total-50, 1), max_total+1)]
    global recent_prod_status_list
    global recent_prod_id_list
    with lock:
        return {'recent_prod_status_list': recent_prod_status_list.copy(),
                'recent_prod_id_list': recent_prod_id_list.copy()}

history_list = list()
pre_list = [[] for i in range(len(ipc_conf))]
diff_items = OrderedDict()
@app.get('/get_history_ng')
async def get_history_ng():
    '''
    走马灯
    '''
    if PRECHECK_IPC not in active_ipc_ids:
        raise HTTPException(503, 'IPC1 is required for this endpoint')
    global CUR_PRODUCTCOUNT_ID
    global history_list
    global pre_list
    global diff_items
    cur_list = [[] for i in range(len(ipc_conf))]
    
    results = [i['history'] if i.get('history') else [] 
               for i in await get_content('/get_history_ng')]

    # lock.acquire()
    try:
        # 与上一次对比，找出最新出现的图片
        for i, h_list in enumerate(results):
            host = ipc_conf[f'ipc-{i}']['host'].replace(':8080',':8011')
            for item in h_list:
                imgname = Path(item['path']).name
                cur_list[i].append(imgname)
                productcount = imgname.split('-')[1]
                if imgname not in pre_list[i]:
                    if diff_items.get(productcount, -1) == -1:
                        diff_items[productcount] = list()
                    diff_items[productcount].append({
                    'path': f'{host}/static/'+imgname,
                    'labelKey': item['labelKey'],
                    'board':item['board'],
                    'camera':item['camera']
                    })
            
        # 更新上一次的图片记录
        pre_list = deepcopy(cur_list)

        # 对比最后一个相机的产品ID，将小于此ID的数据加进history_list进行显示，并将添加后的产品从diff_items删除
        keys = list(diff_items.keys())
        keys.sort(key=lambda x:int(x))
        for key in keys:
            if int(key) > int(CUR_PRODUCTCOUNT_ID):
                break
            history_list.extend(diff_items[key])
            diff_items.pop(key, -1)
        logger.info(f"history_list {len(history_list)}")
        # history_list控制最多保留1000张图片
        while len(history_list) > 1000:
            history_list.pop(0)
        
    except Exception as e:
        logger.exception("ERROR: ")
    # lock.acquire()
        
    # for i, h_list in enumerate(results):
    #     host = ipc_conf[f'ipc-{i}']['host'].replace(':8080',':8011')
    #     history_list += [{
    #         'path': f'{host}/static/'+Path(item['path']).name,
    #         'labelKey': item['labelKey'],
    #         'board':item['board'],
    #         'camera':item['camera']
    #     } for item in h_list]
    # history_list.sort(key=lambda x: TM_pattern.search(x['path']).group(),
    #                   reverse=True)
    new_history_list = history_list[::-1]
    return {"history": new_history_list}

@app.get('/get_current_prod')
async def get_current_prod():
    '''
    获取当前工程名
    '''
    results = await get_content('/get_current_prod')
    prod = [list(i.values()) for i in results]
    return (prod[0][0] if all([p for p in prod]) else '')

@app.get('/get_current_lot')
async def get_current_lot_number():
    '''
    获取当前批号
    '''
    results = await get_content('/get_current_lot')
    lot = [list(i.values()) for i in results]
    return (lot[0][0] if all([l for l in lot]) else '')

@app.get("/get_prod_list")
async def get_prod_list():
    '''
    获取产品
    所有机器都有的产品
    '''
    results = await get_content('/get_prod_list')
    prod = [list(i.values()) for i in results]
    # exists in all list
    all_prod = [p for p in prod[0] if all([p in pl for pl in prod])]
    return all_prod

@app.post('/start_run')
async def post_start_run(
    StartRunPostData:schemas.StartRunPostData
):
    '''
    开启暂停检测
    '''
    results = await post_content('/start_run', {'run':StartRunPostData.run})
    return results[0]

@app.post('/reset_calculation')
async def post_reset_calucation():
    '''
    计数清零
    '''
    results = await post_content('/reset_calculation', {'reset':1})
    return results[0]

@app.post('/set_current_prod')
async def post_set_current_prod(
        SetCurrentProdData: schemas.SetCurrentProdData
    ):
    '''
    产品切换
    '''
    results = await post_content('/set_current_prod', 
                                 {'prod':SetCurrentProdData.prod})
    return results[0]

@app.post('/colect_signals')
async def post_colect_signals(SignalMsg: schemas.SignalMsg):
    """接收一帧检测结果。同一产品同一逻辑帧以最后收到的结果为准。"""
    try:
        ipc_index = int(SignalMsg.ipc) - 1
        board_id = int(SignalMsg.boardId)
        source = result_source(ipc_index, board_id, int(SignalMsg.logicId))
        productcount = product_key(SignalMsg.productcount)
        capture = int(SignalMsg.captureImageTime)
        if source in DISABLED_LOGIC_SOURCES:
            logger.warning("[DEBUG PLC] Ignoring frame from disabled logic station productcount=%s ipc=%s "
                           "board=%s logicId=%s frame=%s",
                           productcount, ipc_index + 1, board_id, source[1], capture)
            return 0
        if not 1 <= capture <= LOGIC_CAPTURE_COUNTS[source[0]][source[1]]:
            raise ValueError(f"Invalid frame {capture} for source {source}")
        frame = (*source, capture)
        result_value = int(SignalMsg.result)
        if result_value not in (1, 2):
            raise ValueError(f"Invalid detector result: {result_value}")

        with lock:
            state = get_product_result_state(productcount)
            if IS_CHECK_SCAN_PLAN_SOURCE and state['surface_writes'] is not None and source not in state['expected']:
                raise ValueError(f"Unexpected result for product {productcount}, source {source}")
            previous = state['final'].get(frame)
            if previous == result_value:
                return 0
            state['final'][frame] = result_value
            received = len(state['final'])
        if previous is not None:
            logger.info("[DEBUG PLC] Frame result replaced productcount=%s ipc=%s logicId=%s "
                        "frame=%s previous=%s result=%s", productcount, ipc_index + 1, source[1],
                        capture, 'OK' if previous == 1 else 'NG', 'OK' if result_value == 1 else 'NG')
        logger.info("[DEBUG PLC] Frame received productcount=%s ipc=%s board=%s logicId=%s frame=%s result=%s received_frames=%s",
                    productcount, ipc_index + 1, board_id, source[1], capture,
                    'OK' if result_value == 1 else 'NG', received)
        return 0
    except Exception as error:
        logger.exception("Failed to accept detector result")
        raise HTTPException(status_code=409, detail=str(error))

@app.post('/set_current_lot')
async def post_set_current_lot(
       SetCurrentLotData: schemas.SetCurrentLotData
    ):
    '''
    设置批号
    '''
    results = await get_content('/get_run_status')
    status = [{"name":f'IPU{i}',"status":False 
               if result.get('error') else True} 
               for i, result in enumerate(results)]
    if not all([i['status'] for i in status]):
        raise HTTPException(400, 'Bad Request')
    results = await post_content('/set_current_lot', 
                                 {'lot':SetCurrentLotData.lot})
    return results[0]

# combine defect report
async def combine_defect_report(i_ipc:int, defect_reports: list, delta_minutes:int=10)->list:
    combined_prod_items:Dict[str,List[Dict]] = defaultdict(list)
    try:
        # combine items
        for prod_item in defect_reports:
            defect_no = 0
            for defect_key, defect_n in prod_item.items():
                if 'defect' in defect_key and int(defect_n) > 0:
                    defect_no = i_ipc * PC_DEFECT_NUM + int(defect_key[6:])
                    break
            prod_no = prod_item['prod_no']
            if not combined_prod_items.get(prod_no):
                combined_prod_items[prod_no]=[{
                    'time': date_parse(prod_item['time']),
                    'prod': prod_item['prod'],
                    'lot': prod_item['lot'],
                    'prod_no': prod_no,
                    'defect_no': defect_no
                }]
            else:
                prod_list = deepcopy(combined_prod_items[prod_no])
                exist_same = False
                for prod_list_item in prod_list:
                    time1 = prod_list_item['time']
                    time2 = date_parse(prod_item['time'])
                    delta = ((time1 - time2) if time1 > time2 else (time2 - time1))
                    if delta < timedelta(minutes=delta_minutes) \
                    and prod_list_item['prod'] == prod_item['prod'] and prod_list_item['lot'] == prod_item['lot']:
                        # same product because same prod_no and time diff within 10 minutes
                        exist_same = True
                        break
                if not exist_same:
                    combined_prod_items[prod_no].append({
                        'time': date_parse(prod_item['time']),
                        'prod': prod_item['prod'],
                        'lot': prod_item['lot'],
                        'prod_no': prod_no,
                        'defect_no': defect_no
                    })
    except:
        raise HTTPException(400, 'Bad Request!')
    return combined_prod_items

@app.get("/get_real_report_with_lot")
async def get_report_with_lot(
        startTime:int,
        endTime:int,
        prod:str,
        board:int,
        lot: Optional[str]=None
    ):
    '''
    查询报表
    '''
    if PRECHECK_IPC not in active_ipc_ids:
        raise HTTPException(503, 'IPC1 is required for this endpoint')
    iBoardKey = 0                     # 选择所有工位查询时，总数以iBoardKey工位的为准
    iDeltaMinutes = 10                # prod_no相同，但时间差超过iDeltaMinutes分钟时算新的记录
    iTimeout = 30                     # 查询超时时间
    bIsQueryAllBoard = (-1 == board)  # 查询所有工位的标志
    report_results = await get_content(
        f'/get_report_with_lot?startTime={startTime}&endTime={endTime}&prod={prod}&board={board or "-1"}&lot={lot or "-1"}', iTimeout)
    single_board_results = list()
    if bIsQueryAllBoard:
        single_board_results = await get_content(
            f'/get_report_with_lot?startTime={startTime}&endTime={endTime}&prod={prod}&board={iBoardKey}&lot={lot or "-1"}', iTimeout)
    prod_results = await get_content(
        f'/get_defect?startTime={startTime}&endTime={endTime}&prod={prod}&board={board or "-1"}&lot={lot or "-1"}', iTimeout)

    # with async
    async_combined_list = list() # 对每一台工控的defect数据异步整理(按照prod_no归纳)，其结果放在该列表中
    split_num = 100   # 切成若干等分异步处理会加快合并速度
    tasks = list()
    for i_ipc in range(len(ipc_conf)):
        ipc_defect_list = list(prod_results[i_ipc].values())
        m = (int)(len(ipc_defect_list) / split_num)
        if m > 0:          
            for n in range(split_num):
                defect_reports = (ipc_defect_list[n*m : (n+1)*m] if (n != split_num -1) else ipc_defect_list[n*m:])
                tasks.append(asyncio.create_task(combine_defect_report(i_ipc, defect_reports, iDeltaMinutes)))
        else:
            tasks.append(asyncio.create_task(combine_defect_report(i_ipc, ipc_defect_list, iDeltaMinutes)))
    async_combined_list = await asyncio.gather(*tasks)

    combined_prod_items = async_combined_list[0]
    if len(async_combined_list) > 1:
        for prod_item in async_combined_list[1:]:
            for prod_no, item_list in prod_item.items():
                if not combined_prod_items.get(prod_no):
                    combined_prod_items[prod_no] = item_list
                else:
                    prod_list = deepcopy(combined_prod_items[prod_no])
                    for item1 in item_list:
                        exist_same = False
                        for item2 in prod_list:
                            delta = ((item1['time'] - item2['time']) if item1['time'] > item2['time'] else (item2['time'] - item1['time']))
                            if delta < timedelta(minutes=iDeltaMinutes) \
                                and item1['prod'] == item2['prod'] and item1['lot'] == item2['lot']:
                                # same product because same prod_no and time diff within 10 minutes
                                exist_same = True
                                break
                        if not exist_same:
                            combined_prod_items[prod_no].append(item1)

    prod_item_list = list()
    for prod_tiems in combined_prod_items.values():
        prod_item_list += prod_tiems
    prod_item_list.sort(key=lambda x:x['time'])

    # combine report items
    report_item_list = list()
    for i_ipc, report_list in enumerate(report_results):
        for report_item in report_list.values():           
            if 0 == int(report_item.get('total', 0)):   # 总数为0的不加入计数
                continue
            new_item = {f'defect{i}':0 for i in range(1, PC_DEFECT_NUM * len(ipc_conf) + 1)}
            for key, value in report_item.items():
                if 'defect' in key and 'total' not in key:
                    defect_index = i_ipc * PC_DEFECT_NUM + int(key[6:])
                    new_item[f'defect{defect_index}'] = value
                elif "time" == key:
                    new_item[key] = date_parse(report_item['time'])
                else:
                    new_item[key] = value
                new_item['real'] = {"total": 0, "total_defect": 0}
            report_item_list.append(new_item)
    report_item_list.sort(key=lambda x:x['time'])   # sort

    if len(report_item_list) < 1:
        return {}
        
    if bIsQueryAllBoard:
        # single board report
        if len(single_board_results) > CUR_IPC_ID and CUR_IPC_ID >= 0:
            single_report_list = list()
            for report_item in single_board_results[CUR_IPC_ID].values():
                if 0 == int(report_item.get('total', 0)):   # 总数为0的不加入计数
                    continue
                new_item = dict()
                new_item['time'] = date_parse(report_item['time'])
                new_item['total'] = report_item['total']
                new_item['prod'] = report_item['prod']
                new_item['lot'] = report_item['lot']
                single_report_list.append(new_item)
            single_report_list.sort(key=lambda x:x['time'])  # sort

        single_report_index = 0
        for report in report_item_list:
            if single_report_index >= len(single_report_list):
                break
            while single_report_index < len(single_report_list):
                single_item = single_report_list[single_report_index]
                if single_item['time'] <= report['time'] \
                    and single_item['lot'] == report['lot'] and single_item['prod'] == report['prod']:
                    report['real']['total'] += int(single_item['total'])
                    single_report_index += 1
                else:
                    break
        
        # 如果 single_report 存在某条数据比 report的最晚时间还大时，则统计到report 最后一条数据中
        while single_report_index < len(single_report_list):
            report_item_list[-1]['real']['total'] += int(single_item['total'])
            single_report_index += 1
    
    prod_index = 0
    for report in report_item_list:
        while prod_index < len(prod_item_list):
            current_prod_item = prod_item_list[prod_index]
            if current_prod_item['time'] <= report['time']:
                report['real']['total_defect'] = report['real'].get('total_defect', 0) + 1
                report['real'][f'defect{current_prod_item["defect_no"]}'
                    ] = report['real'].get(f'defect{current_prod_item["defect_no"]}', 0) + 1
                prod_index += 1
            else:
                break

    # 如果defect表格中的数据比report记录的最大时间还大时，将其统计在report最后一条数据中
    while prod_index < len(prod_item_list):
        report_item_list[-1]['real']['total_defect'] = report['real'].get('total_defect', 0) + 1
        report_item_list[-1]['real'][f'defect{prod_item_list[prod_index]["defect_no"]}'
            ] = report_item_list[-1]['real'].get(f'defect{prod_item_list[prod_index]["defect_no"]}', 0) + 1
        prod_index += 1
    return report_item_list

@app.get('/get_cameras')
async def get_cameras(
    board:int
):
    '''
    获取相机
    '''
    res:Dict[str, List[str]]  = { "cameras" : [] }
    if CAMERAS_MAPPING.get(f'CAM{board}') is None:
        return res
    if CAMERAS_MAPPING[f'CAM{board}']['ipc'] not in ipc_conf:
        return res
    async with ClientSession() as session:
        host:str = ipc_conf[CAMERAS_MAPPING[f'CAM{board}']['ipc']]['host']
        url = f"{host}/get_cameras?board={CAMERAS_MAPPING[f'CAM{board}']['index']}"
        res = await GET(url, session)
    if res.get('cameras'):
        res['cameras'] = [f'CAM{board}']
    return res

@app.on_event("startup")
def startup_event():
    threading.Thread(target=defect_record_db_worker, daemon=True).start()
    if len(active_ipc_ids) < len(camera_layout):
        logger.info("Skipping PLC polling and QR listeners with only one IPC enabled")
        return
    threading.Thread(target=plc_result_request_worker, daemon=True).start()
    for hand, hand_config in HAND_CONFIG.items():
        if not hand_config['scan_enabled']:
            logger.info(f"QR scanning disabled for {hand} hand")
            continue
        threading.Thread(
            target=simple_tcp_server,
            kwargs={
                'host': hand_config['scan_host'],
                'port': hand_config['scan_port'],
                'hand': hand,
            },
            daemon=True,
        ).start()

def send_clear_to_PLC():
    PLC_send_clear_address = CONFIGURATION["SEND_CLEAR_ADDRESS"]
    if PLC_send_clear_address is None or int(PLC_send_clear_address) < 0:
        logger.warning("Skip PLC clear because SEND_CLEAR_ADDRESS is unset")
        return False
    try:
        result = plc_write_register(PLC_send_clear_address, 1)
        if not result.isError():
            logger.info("Send clear to PLC successfully")
            return True
        logger.error("PLC clear write failed: %s", result)
    except Exception:
        logger.exception("PLC clear write failed")
    return False

IS_ENABLE_TIMING_CLEAR = CONFIGURATION.get('IS_ENABLE_TIMING_CLEAR', False)
boarddict = dict(CONFIGURATION["cameraToBoard"]) if IS_ENABLE_TIMING_CLEAR else {}
saveFirstTimeData = OrderedDict()
saveLastTimeData = OrderedDict()
timecounts = [0] * len(CONFIGURATION["timeIntervalList"]) if IS_ENABLE_TIMING_CLEAR else []

@app.post('/colect_productcount')
async def post_colect_productcount(
    ProductCountMsg: schemas.ProductCountMsg
    ):
    global saveFirstTimeData
    global saveLastTimeData
    global boarddict
    global timecounts
    try:
        ipc = int(ProductCountMsg.IPC) - 1
        physical_board = int(ProductCountMsg.board)
        source = result_source(ipc, physical_board, int(ProductCountMsg.logicId))
        # 旧前置计时清机是独立功能。关闭时不读取旧工位拓扑和计时配置。
        if ipc != PRECHECK_IPC or not IS_ENABLE_TIMING_CLEAR:
            return {'data': True}
        productcount = product_key(ProductCountMsg.productCount)
        captureImageTime = int(ProductCountMsg.captureImageTime)
    except (ValueError, RuntimeError) as error:
        raise HTTPException(status_code=409, detail=str(error))

    camId = int(CONFIGURATION['UISetting']['common']['computerToCamera'][ipc][physical_board][3:]) + 1
    boardId = int(get_real_boardId(camId, boarddict))
    result = False
    curtime = datetime.now()
    lock.acquire()
    logger.info("IPC:{}, Time:{}, Board:{}, CamID:{}, Productcount:{}, CaptureImageTime:{}".format(ipc+1, curtime, boardId, camId, productcount, captureImageTime))
    try:
        if captureImageTime == LOGIC_CAPTURE_COUNTS[source[0]][source[1]]:
            if saveLastTimeData.get(str(productcount), -1) == -1:
                saveLastTimeData[str(productcount)] = [0 for _ in range(len(boarddict))]
            if saveLastTimeData[str(productcount)][boardId-1]==0:
                saveLastTimeData[str(productcount)][boardId-1] = curtime

        if captureImageTime == 1:
            if saveFirstTimeData.get(str(productcount), -1) == -1:
                saveFirstTimeData[str(productcount)] = [0 for _ in range(len(boarddict))]
            if saveFirstTimeData[str(productcount)][boardId-1]==0:
                saveFirstTimeData[str(productcount)][boardId-1] = curtime
                if boardId != 1 and saveFirstTimeData[str(productcount)][boardId-1] != 0 and saveLastTimeData[str(productcount)][boardId-2] != 0:
                    # logger.info("Board{}  productcount: {}, firsttime: {}, Board{} lasttime: {}".format(productcount, boardId, saveFirstTimeData[str(productcount)][boardId-1], 
                    #                     boardId-1,saveLastTimeData[str(productcount)][boardId-2]))
                    difftime = saveFirstTimeData[str(productcount)][boardId-1] - saveLastTimeData[str(productcount)][boardId-2]
                    if difftime.total_seconds()>=float(CONFIGURATION["timeIntervalList"][boardId-2]) or difftime.total_seconds()<=float(CONFIGURATION["timeIntervalListReverse"][boardId-2]):
                        timecounts[boardId-2] += 1
                        logger.error("Board{}, productcount: {}, firsttime: {}, Board{} lasttime: {}, time interval:{}s".format(boardId, productcount, saveFirstTimeData[str(productcount)][boardId-1], 
                                        boardId-1,saveLastTimeData[str(productcount)][boardId-2], difftime.total_seconds()))
                        logger.error("time interval counts:{}".format(timecounts))
                    else:
                        timecounts[boardId-2] = 0
                    if timecounts[boardId-2] >= float(CONFIGURATION["timeIntervalCount"][boardId-2]) or difftime.total_seconds()<=float(CONFIGURATION["timeIntervalListReverse"][boardId-2]):
                        result = send_clear_to_PLC()
                    if result:
                        saveFirstTimeData.clear()
                        saveLastTimeData.clear()
                        timecounts = [0] * len(CONFIGURATION["timeIntervalList"])
        while len(saveLastTimeData) > 50:
            saveLastTimeData.popitem(last = False)
        while len(saveFirstTimeData) > 50:
            saveFirstTimeData.popitem(last = False)
    except Exception as e:
        logger.error(e)
    lock.release()
    return {'data': 1}

@app.post('/colect_defects_informations')
async def post_colect_defects_informations(
    data: schemas.DefectInformations
    ):
    global defectInformationsDict
    save_data_length = 50
    new_defect_informations = list(set(list(map(tuple, data.defectInformations))))
    label_dict = CONFIGURATION['UISetting']['i18n']['chn']['common']['label']
    suface_dict = CONFIGURATION['CAM_TO_SURFACE']
    robot_surfaces = CONFIGURATION['ROBOT_LOGIC_TO_SURFACE']
    for information in new_defect_informations:
        defect_information = dict()
        ipc = int(information[0][-1])-1
        boardId = information[2]
        camId = int(CONFIGURATION['UISetting']['common']['computerToCamera'][ipc][int(boardId)][3:])
        productcount = product_key(information[3])
        # server 已按逻辑面转换成 IPC 类别，物理相机仅用于展示。
        logic_id = int(information[10])
        defect_no = ipc * PC_DEFECT_NUM + int(information[4]) - 1
        defect_information["type"] = label_dict.get(f'defect{defect_no}')
        defect_information["region"] = robot_surfaces[logic_id] if ipc == ROBOT_IPC else suface_dict.get(str(camId))
        defect_information['coordinate'] = dict()
        defect_information['coordinate']['x'] = information[5]
        defect_information['coordinate']['y'] = information[6]
        defect_information['coordinate']['pixelEquivalent'] = CONFIGURATION['CAM_PIXEL_EQUIVALENT'][str(camId)]
        defect_information['attribute'] = dict()
        defect_information['attribute']['lenghth'] = information[7]
        defect_information['attribute']['width'] = information[8]
        defect_information['attribute']['area'] = information[9]
        defect_information['cameraId']= str(camId + 1)
        defect_information['captureTimes'] =information[1]

        lock.acquire()
        if productcount not in defectInformationsDict:
            defectInformationsDict[productcount] = list()
        defectInformationsDict[productcount].append(defect_information)
        while(len(defectInformationsDict) > save_data_length):
            defectInformationsDict.popitem(last = False)
        lock.release()

    return {'data': True}

import socket
def simple_tcp_server(
        host='0.0.0.0',
        port=5000,
        hand: str = 'left',
    ):
    """
    简单的TCP服务器，单连接处理
    """
    global QRcodeDict
    global QRcodeHandDict
    save_data_length = 50

    # 创建socket对象
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    
    # 设置端口重用（避免Address already in use错误）
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    
    # 绑定地址和端口
    server_socket.bind((host, port))
    
    # 开始监听，最大连接数5
    server_socket.listen(5)
    logger.info(f"服务器启动，监听 {host}:{port}")
    
    try:
        while True:
            # 接受客户端连接
            client_socket, client_address = server_socket.accept()
            # logger.info(f"新连接来自: {client_address}")
            
            # 接收数据
            try:
                client_socket.settimeout(QR_SOCKET_RECV_TIMEOUT_SECONDS)
                raw_data = client_socket.recv(1024)
                if not raw_data:
                    logger.warning(
                        f"QR client disconnected before sending data, client:{client_address}"
                    )
                    client_socket.close()
                    continue
                data = raw_data.decode('utf-8')
            except socket.timeout:
                logger.warning(
                    f"QR client recv timeout after {QR_SOCKET_RECV_TIMEOUT_SECONDS}s, "
                    f"client:{client_address}"
                )
                client_socket.close()
                continue
            except (OSError, UnicodeDecodeError) as e:
                logger.error(f"QR client recv failed, client:{client_address}, catch:{e}")
                client_socket.close()
                continue
            plc_read_success = False
            for retry_index in range(QR_PLC_READ_MAX_RETRIES):
                try:
                    qr_productcount = read_scan_product(hand)
                    if qr_productcount is not None:
                        mes_data = query_mes_for_product(data, hand, qr_productcount)
                        with lock:
                            previous_scan = QRcodeHandDict.get(qr_productcount)
                            if previous_scan is not None and (
                                previous_scan['hand'] != hand or previous_scan['qrcode'] != data
                            ):
                                logger.error("Conflicting QR message for product %s", qr_productcount)
                                break
                            QRcodeDict[qr_productcount] = data
                            QRcodeHandDict[qr_productcount] = {
                                'hand': hand,
                                'qrcode': data,
                                'productcountID': qr_productcount,
                                'receivedAt': datetime.now(),
                            }
                            MESProductData.setdefault(qr_productcount, mes_data)
                        plc_read_success = True
                        break
                    logger.warning("No active PLC scan trigger for %s QR message", hand)
                except Exception as e:
                    logger.error(
                        f"PLC read QR productcount exception, "
                        f"retry:{retry_index + 1}/{QR_PLC_READ_MAX_RETRIES}, catch:{e}"
                    )
                if retry_index + 1 < QR_PLC_READ_MAX_RETRIES:
                    time.sleep(QR_PLC_READ_RETRY_INTERVAL_SECONDS)

            if not plc_read_success:
                logger.error(
                    f"PLC read QR productcount exhausted, drop qrcode:{data}, "
                    f"client:{client_address}"
                )
            
            while len(QRcodeDict)>save_data_length:
                lock.acquire()
                QRcodeDict.popitem(last = False)
                lock.release()

            # # 发送响应
            # response = f"服务器已收到: {data}"
            # client_socket.send(response.encode('utf-8'))
            
            # 关闭客户端连接
            client_socket.close()
            # logger.info(f"连接已关闭: {client_address}")
            
    except KeyboardInterrupt:
        logger.info("\n服务器关闭")
    finally:
        server_socket.close()

if __name__=="__main__":
    import uvicorn
    uvicorn.run(app=app, host=configured_ips[CUR_IPC_ID], port=9010)
