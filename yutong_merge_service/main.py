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
from itertools import chain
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
CUR_IPC_ID = 1
CURRENT_IPC = f'ipc-{CUR_IPC_ID}'

app = FastAPI()

CONFIGURATION = json.loads(Path('configuration.json').read_text())
ipc_conf = {
    'ipc-0': {
        'host':f'http://{CONFIGURATION.get("PC0_IP")}:8080',
    },
    'ipc-1': {
        'host':f'http://{CONFIGURATION.get("PC1_IP")}:8080',
    },
    'ipc-2': {
        'host':f'http://{CONFIGURATION.get("PC2_IP")}:8080',
    },
}
MES_IP = CONFIGURATION.get("MES_IP")
MES_PL_CODE = CONFIGURATION.get("MES_PL_CODE")
PC_DEFECT_NUM = CONFIGURATION['UISetting']['common']['defectNumber']
CAMERA_NUM = CONFIGURATION['UISetting']['common']['cameraNumber']

BOARD_NUM = len(CONFIGURATION['UISetting']['common']['DetectorToCategory'])
CAMERAS_MAPPING: Dict[str, Dict[str, Any]]  = {
    i[1]:{'ipc':f'ipc-{i[0][0]}',
          'index': i[0][1]} for i in list(
        chain(*[
            list(zip([[i, a] for a in range(len(cam_list))], cam_list))
                for i, cam_list in enumerate(
                    CONFIGURATION['UISetting']['common']['computerToCamera']
                )
        ])
    )
}
TM_pattern = re.compile(r'TM\d+-\d+.\d+')
#定义plc连接
ClientPlc=ModbusTcpClient(CONFIGURATION.get("PLC_IP"),port=502)
lock=threading.Lock()
SaveResultData = OrderedDict()
MesDataDict = OrderedDict()
recent_prod_status_list = list()
recent_prod_id_list = list()
QRcodeDict = OrderedDict()
QRcodeHandDict = OrderedDict()
MESProductData = OrderedDict()
defectInformationsDict = OrderedDict()
isClearDict = OrderedDict()
CUR_PRODUCTCOUNT_ID = -1
QR_HOST = CONFIGURATION.get("QR_HOST") 
QR_PORT = CONFIGURATION.get("QR_PORT")
QR_PRODUCTCOUNT_ADDRESS = CONFIGURATION.get("QR_PRODUCTCOUNT_ADDRESS")
QR_HAND_CONFIG = {
    'left': {
        'host': CONFIGURATION.get('QR_LEFT_HOST', QR_HOST),
        'port': int(CONFIGURATION.get('QR_LEFT_PORT', QR_PORT)),
        'productcount_address': CONFIGURATION.get(
            'QR_LEFT_PRODUCTCOUNT_ADDRESS', QR_PRODUCTCOUNT_ADDRESS
        ),
    },
    'right': {
        'host': CONFIGURATION.get('QR_RIGHT_HOST', QR_HOST),
        'port': int(CONFIGURATION.get('QR_RIGHT_PORT', QR_PORT)),
        'productcount_address': CONFIGURATION.get(
            'QR_RIGHT_PRODUCTCOUNT_ADDRESS', QR_PRODUCTCOUNT_ADDRESS
        ),
    },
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
IS_CLEAR_ADDRESS = CONFIGURATION.get("IS_CLEAR_ADDRESS")
PLC_CURRENT_PRODUCTCOUNT_ADDRESS = CONFIGURATION.get("PLC_CURRENT_PRODUCTCOUNT_ADDRESS")
PLC_SEND_RESULT_ADDRESS = CONFIGURATION.get("PLC_SEND_RESULT_ADDRESS")
PLC_CLEAR_ID_FLAG_ADDRESS = CONFIGURATION.get("PLC_CLEAR_ID_FLAG_ADDRESS")
OPTIONAL_SURFACE_ENABLE_ADDRESSES = {
    'left_edge': CONFIGURATION.get('LEFT_EDGE_ENABLE_ADDRESS', 60),
    'left_short': CONFIGURATION.get('LEFT_SHORT_ENABLE_ADDRESS', 61),
    'right_edge': CONFIGURATION.get('RIGHT_EDGE_ENABLE_ADDRESS', 62),
    'right_short': CONFIGURATION.get('RIGHT_SHORT_ENABLE_ADDRESS', 63),
}
DEFECT_RECORD_DB = DataBase()
if not DEFECT_RECORD_DB.init_defect_information_table():
    logger.error(f"Init defect information table failed: {DEFECT_RECORD_DB.get_last_error()}")
DEFECT_RECORD_QUEUE = Queue(maxsize=int(CONFIGURATION.get("DEFECT_RECORD_QUEUE_SIZE", 10000)))
DEFECT_RECORD_MAX_BACKFILL_COUNT = max(
    int(CONFIGURATION.get("DEFECT_RECORD_MAX_BACKFILL_COUNT", 200)),
    1
)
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

def get_plc_result_info(
        productcount_id: str,
        result_data: Optional[List[int]],
        ok_val: int,
        ng_val: int
    ) -> Dict[str, Any]:
    if not result_data or any(result == 0 for result in result_data):
        return {}
    ok_bool = all(result == ok_val for result in result_data)
    merge_msg = (int(productcount_id) << 2) | (ok_val if ok_bool else ng_val)
    return {
        'okBool': ok_bool,
        'finalResult': 'OK' if ok_bool else 'NG',
        'mergeMsg': merge_msg,
    }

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


def prepare_defect_record_instance(
        productcount_id: str,
        event_time: Optional[datetime] = None,
        force_new: bool = False
    ) -> str:
    productcount_id = str(productcount_id)
    event_time = event_time or datetime.now()
    with DEFECT_RECORD_IDENTITY_LOCK:
        completed = DEFECT_RECORD_COMPLETED_INSTANCES.get(productcount_id)
        if completed is None:
            return 'active'

        elapsed_seconds = max(
            (event_time - completed['completed_at']).total_seconds(),
            0
        )
        if force_new or elapsed_seconds >= DEFECT_RECORD_MATCH_WINDOW_SECONDS:
            DEFECT_RECORD_COMPLETED_INSTANCES.pop(productcount_id, None)
            DEFECT_RECORD_ACTIVE_IDENTITIES.pop(productcount_id, None)
            return 'new'
        return 'duplicate'


def is_defect_record_instance_completed(productcount_id: str) -> bool:
    with DEFECT_RECORD_IDENTITY_LOCK:
        return str(productcount_id) in DEFECT_RECORD_COMPLETED_INSTANCES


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

# 输入分UI的ipc和工位号，输出对应工位在合并UI中的工位号
def get_real_camera_index(ipc: int, idx: int) -> int:
    for cam_key, cam_value in CAMERAS_MAPPING.items():
        if f'ipc-{ipc}' == cam_value.get('ipc') and idx == cam_value.get('index'):
            return int(cam_key[len('CAM'): ])
    return -1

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


def apply_mes_surface_requirements(productcount: str, hand: str, mes_data: Dict[str, Any]):
    """仅在 MES 明确返回布尔规则时写入可选面决策；HR40/HR41 不由 PC 处理。"""
    requirements = mes_data.get('required_surfaces')
    if not isinstance(requirements, dict):
        return
    address_keys = {
        'edge': f'{hand}_edge',
        'short': f'{hand}_short',
    }
    for surface, address_key in address_keys.items():
        enabled = requirements.get(surface)
        if not isinstance(enabled, bool):
            continue
        if not ClientPlc.connect():
            logger.error(f"PLC connect failed while writing MES surface rule, product:{productcount}")
            return
        result = ClientPlc.write_register(
            OPTIONAL_SURFACE_ENABLE_ADDRESSES[address_key],
            1 if enabled else 0,
        )
        if result.isError():
            logger.error(
                f"MES surface rule write failed, product:{productcount}, "
                f"hand:{hand}, surface:{surface}, result:{result}"
            )

@app.get('/get_pc_status')
async def get_pc_status():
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
    return {'recent_prod_status_list':recent_prod_status_list,
    'recent_prod_id_list':recent_prod_id_list}

history_list = list()
pre_list = [[] for i in range(len(ipc_conf))]
diff_items = OrderedDict()
@app.get('/get_history_ng')
async def get_history_ng():
    '''
    走马灯
    '''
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

PLC_RESET_NUM = 0       # 记录清除产能的次数
PREVIOUS_SHIFT_ID = ''  # 记录上次的班次，换班时PLC_RESET_NUM计数复位
PRE_NEED_PRODUCTCOUNT=-1
NG_SUMS=0
global_result_list = OrderedDict()
global_send_fail_list = []   # 收到plc请求，但未发送成功的产品号
@app.post('/colect_signals')
async def post_colect_signals(
        SignalMsg: schemas.SignalMsg
    ):  
    global SaveResultData
    global MesDataDict
    global PLC_RESET_NUM
    global PREVIOUS_SHIFT_ID
    global PRE_NEED_PRODUCTCOUNT
    global NG_SUMS
    global global_result_list
    global global_send_fail_list
    global recent_prod_status_list
    global recent_prod_id_list
    global CUR_PRODUCTCOUNT_ID
    global QRcodeDict
    global QRcodeHandDict
    global MESProductData
    global defectInformationsDict
    global isClearDict
    #step1:To save result data。
    i_ipc = int(SignalMsg.ipc) - 1
    boardId = SignalMsg.boardId
    result = SignalMsg.result
    productcount = SignalMsg.productcount
    is_mes = int(SignalMsg.mes)
    # is_mes = 0
    #config params.
    sum_boards = CAMERA_NUM
    ok_val=1
    ng_val=2
    save_data_length=50
    cur_need_plc_address = PLC_CURRENT_PRODUCTCOUNT_ADDRESS
    cur_send_result_address = PLC_SEND_RESULT_ADDRESS
    #plc的productcount进行重新复位清零时候的标志位。
    plc_clearId_flag_address = PLC_CLEAR_ID_FLAG_ADDRESS
    lock_acquired = False
    current_record_key = None
    plc_cycle_cleared = False
    #step2:If having final result,we read eliminate ID of plc
    label_dict = CONFIGURATION['UISetting']['i18n']['chn']['common']['label']
    camId = CONFIGURATION['UISetting']['common']['computerToCamera'][i_ipc][int(boardId)]
    if camId == CONFIGURATION['UISetting']['common']['computerToCamera'][-1][-1]:
        CUR_PRODUCTCOUNT_ID = productcount

    try:
        if ClientPlc.connect():
            read_result=ClientPlc.read_holding_registers(cur_need_plc_address,1)
            lock.acquire()
            lock_acquired = True
            if not read_result.isError():
                cur_need_productcount=str(read_result.registers[0])
                logger.info("debug PLC cur_need_productcount"+str(cur_need_productcount))
                if int(cur_need_productcount)==0:
                    read_result=ClientPlc.read_holding_registers(plc_clearId_flag_address,1)
                    clear_flag=read_result.registers[0]
                    logger.info("debug PLC clear data flag. " + str(clear_flag))
                    if clear_flag==1:
                        SaveResultData.clear()
                        global_result_list.clear()
                        global_send_fail_list.clear()
                        MesDataDict.clear()
                        recent_prod_status_list.clear()
                        recent_prod_id_list.clear()
                        QRcodeDict.clear()
                        QRcodeHandDict.clear()
                        MESProductData.clear()
                        defectInformationsDict.clear()
                        isClearDict.clear()
                        reset_defect_record_identity_cache()
                        PLC_RESET_NUM = PLC_RESET_NUM + 1
                        NG_SUMS = 0
                        PRE_NEED_PRODUCTCOUNT = -1
                        plc_cycle_cleared = True
                        ClientPlc.write_register(plc_clearId_flag_address, 0)
                signal_time = datetime.now()
                is_signal_rollback = (
                    productcount == cur_need_productcount
                    and int(PRE_NEED_PRODUCTCOUNT) > 0
                    and int(cur_need_productcount) < int(PRE_NEED_PRODUCTCOUNT)
                )
                instance_state = prepare_defect_record_instance(
                    productcount,
                    event_time=signal_time,
                    force_new=is_signal_rollback
                )
                if instance_state == 'new':
                    SaveResultData.pop(productcount, None)
                    MesDataDict.pop(productcount, None)
                    global_result_list.pop(productcount, None)
                    global_send_fail_list[:] = [
                        item for item in global_send_fail_list if item != productcount
                    ]
                accept_signal_data = (
                    instance_state != 'duplicate' and not plc_cycle_cleared
                )
                if plc_cycle_cleared:
                    logger.info(
                        f"Ignore camera result received during PLC clear. "
                        f"productcount:{productcount}, board:{boardId}"
                    )
                if instance_state == 'duplicate':
                    logger.info(
                        f"Ignore duplicate camera result within "
                        f"{DEFECT_RECORD_MATCH_WINDOW_SECONDS}s. productcount:{productcount}, "
                        f"board:{boardId}"
                    )

                if accept_signal_data:
                    if is_mes:
                        if productcount not in MesDataDict:
                            MesDataDict[productcount] = {}
                            MesDataDict[productcount]['ID'] = productcount
                            MesDataDict[productcount]['pl_code'] = MES_PL_CODE
                            MesDataDict[productcount]['region'] = ''
                            MesDataDict[productcount]['msg'] = ''
                    if productcount not in SaveResultData:
                        SaveResultData[productcount]=[]
                    if productcount not in global_result_list:
                        global_result_list[productcount] = [0] * sum_boards
                    SaveResultData[productcount].append(int(result))
                    # get real board index, 0 to 19
                    iRealBoardId = get_real_camera_index(i_ipc, int(boardId))
                    if -1 == iRealBoardId:
                        print("board id error!")
                    if global_result_list[productcount][iRealBoardId] != 0:
                        logger.info(f"error PLC productcount: {productcount}, board: {iRealBoardId}, result: {result}, info: {global_result_list[productcount]}")
                    global_result_list[productcount][iRealBoardId] = int(result)
                    # 整理MES数据
                    if is_mes:
                        MesDataDict[productcount]['totalNums'] = SignalMsg.totalNums
                        MesDataDict[productcount]['NGNums'] = SignalMsg.NGNums
                        MesDataDict[productcount]['OKNums'] = str(int(SignalMsg.totalNums) - int(SignalMsg.NGNums))
                        if (ng_val == int(result)):
                            MesDataDict[productcount]['region'] += ((label_dict[f'workstation-{iRealBoardId + 1}']) + ",")
                            if len(SignalMsg.defects) != 0:
                                defects = SignalMsg.defects.split(',')
                                for defect in defects:
                                    defect_no = i_ipc * PC_DEFECT_NUM + int(defect[len('defect'):])
                                    MesDataDict[productcount]['msg'] += (label_dict.get(f'defect{defect_no}') + ',')

                    if len(SaveResultData) > save_data_length:
                        SaveResultData.popitem(last = False)
                    if len(MesDataDict) > save_data_length:
                        MesDataDict.popitem(last = False)
                    if len(global_result_list) > save_data_length:
                        global_result_list.popitem(last = False)
            else:
                logger.error("PLC Read failed: " + str(read_result))
            # logger.info("debug PLC SaveResultData: {}".format(SaveResultData))
            # cur_need_result_data = SaveResultData.get(cur_need_productcount)  # wu 20250222
            cur_need_result_data = global_result_list.get(cur_need_productcount)
            cur_mes_data = MesDataDict.get(cur_need_productcount)
            is_send_result_data = False
            if (cur_need_result_data is not None):
                # if len(cur_need_result_data) == sum_boards:  # wu 20250222
                if len([x for x in cur_need_result_data if x == 0]) == 0:
                    is_send_result_data = True

            if is_send_result_data:
                SaveResultData.pop(cur_need_productcount, {})  # delete
                if cur_need_productcount in global_send_fail_list:
                    index = max((i for i, val in enumerate(global_send_fail_list) if val == cur_need_productcount), default=-1)
                    global_send_fail_list.pop(index)
            else:
                if (cur_need_productcount not in global_send_fail_list) and (cur_need_result_data is not None):
                        global_send_fail_list.append(cur_need_productcount)
            is_send_mes_data = (is_send_result_data and (1 == is_mes) and (cur_mes_data is not None))
            if is_send_mes_data:
                MesDataDict.pop(cur_need_productcount, {})  # delete
            lock.release()
            lock_acquired = False
            if is_send_result_data:
                all_ones_ok = all(element == ok_val for element in cur_need_result_data)
                cur_send_result_msg = (int(cur_need_productcount) << 2) | (ok_val if all_ones_ok else ng_val)
                save_productcount = int(cur_need_productcount)
                pre_need_productcount = max(int(PRE_NEED_PRODUCTCOUNT), 0)
                save_record_lower_bound = save_productcount
                plc_write_success = False
                is_productcount_rollback = (
                    pre_need_productcount > 0
                    and save_productcount < pre_need_productcount
                )

                if (
                    is_productcount_rollback
                    or not is_defect_record_instance_completed(cur_need_productcount)
                ):
                    logger.info(f"error PLC send fail productcount list:{global_send_fail_list}")
                    for idx in global_send_fail_list:
                        if idx in global_result_list:
                            logger.info(f"error PLC send fail productcount:{idx}, info:{global_result_list.get(idx)}")
                    lock.acquire()
                    lock_acquired = True
                    if all_ones_ok:
                        recent_prod_status_list.append(1)
                        recent_prod_id_list.append(cur_need_productcount)
                    else:
                        NG_SUMS+=1
                        logger.info("error PLC cur_need_productcount:{} ng_sums:{}".format(cur_need_productcount,NG_SUMS))
                        recent_prod_status_list.append(0)
                        recent_prod_id_list.append(cur_need_productcount)
                    while len(recent_prod_status_list) > int(CONFIGURATION['recent_prod_count']):
                        recent_prod_status_list.pop(0)
                        recent_prod_id_list.pop(0)
                    lock.release()
                    lock_acquired = False
                    #step3:To write the result to plc.
                    result = ClientPlc.write_register(cur_send_result_address, cur_send_result_msg)
                    if not result.isError():
                        logger.info("PLC Register write successful.productcount:{} ok_bool:{} merge_msg:{}".format(cur_need_productcount,all_ones_ok,cur_send_result_msg))
                        if is_productcount_rollback:
                            reset_defect_record_identity_cache()
                        plc_write_time = datetime.now()
                        current_record_key = uuid4().hex
                        enqueue_defect_information_record({
                            'recordKey': current_record_key,
                            'productcountID': cur_need_productcount,
                            'okBool': all_ones_ok,
                            'finalResult': 'OK' if all_ones_ok else 'NG',
                            'mergeMsg': cur_send_result_msg,
                            'plcWriteSuccess': True,
                            'plcWriteTime': plc_write_time,
                        }, 'plc_write_success')
                        mark_defect_record_instance_completed(
                            cur_need_productcount,
                            current_record_key,
                            plc_write_time,
                            is_ng=not all_ones_ok
                        )
                        PRE_NEED_PRODUCTCOUNT=cur_need_productcount
                        plc_write_success = True
                    else:
                        logger.error("PLC Register write failed: " + str(result))

                    productcount_gap = save_productcount - pre_need_productcount
                    if not plc_write_success:
                        # PLC写失败时只记录当前产品，避免后续请求重复批量补录。
                        save_record_lower_bound = save_productcount - 1
                    elif productcount_gap <= 0:
                        # 清机或产品ID回退时只记录当前产品。
                        logger.info(
                            f"PLC productcount reset or rollback. previous:{pre_need_productcount}, "
                            f"current:{save_productcount}"
                        )
                        save_record_lower_bound = save_productcount - 1
                    elif productcount_gap > DEFECT_RECORD_MAX_BACKFILL_COUNT:
                        logger.warning(
                            f"PLC productcount gap too large, skip bulk db backfill. "
                            f"previous:{pre_need_productcount}, current:{save_productcount}, "
                            f"gap:{productcount_gap}, limit:{DEFECT_RECORD_MAX_BACKFILL_COUNT}"
                        )
                        save_record_lower_bound = save_productcount - 1
                    else:
                        save_record_lower_bound = pre_need_productcount

                savedata = {}
                try:
                    while save_productcount > save_record_lower_bound:
                        productcount_key = str(save_productcount)
                        savedata = dict()
                        savedata['qrcode'] = QRcodeDict.get(productcount_key)
                        savedata['productcountID'] = productcount_key
                        savedata['datetime'] = datetime.now()
                        savedata['defects'] = defectInformationsDict.get(productcount_key)
                        if (
                            productcount_key == cur_need_productcount
                            and current_record_key
                        ):
                            savedata['recordKey'] = current_record_key
                        savedata.update(get_plc_result_info(
                            productcount_key,
                            global_result_list.get(productcount_key),
                            ok_val,
                            ng_val
                        ))
                        save_productcount -= 1
                        enqueue_defect_information_record(savedata, 'colect_signals')
                except Exception as e:
                    logger.error(f"Build defect information db record failed!, data:{savedata}, catch: {e}")
                    
                if plc_write_success:
                    lock.acquire()
                    lock_acquired = True
                    try:
                        SaveResultData.pop(cur_need_productcount, None)
                        MesDataDict.pop(cur_need_productcount, None)
                        global_result_list.pop(cur_need_productcount, None)
                        QRcodeDict.pop(cur_need_productcount, None)
                        QRcodeHandDict.pop(cur_need_productcount, None)
                        MESProductData.pop(cur_need_productcount, None)
                        defectInformationsDict.pop(cur_need_productcount, None)
                        isClearDict.pop(cur_need_productcount, None)
                        global_send_fail_list[:] = [
                            item for item in global_send_fail_list
                            if item != cur_need_productcount
                        ]
                    finally:
                        lock.release()
                        lock_acquired = False
        else:
            ClientPlc.connect()
            logger.error("PLC Could not connect.")
    except Exception as e:
        if lock_acquired:
            lock.release()
        logger.exception("Exception: ")
        logger.error(f"PLC Could not connect to plc1. return {e}")
    return 0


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
            new_item = {f'defect{i}':0 for i in range(1,PC_DEFECT_NUM*3+1)}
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
    for hand, qr_config in QR_HAND_CONFIG.items():
        threading.Thread(
            target=simple_tcp_server,
            kwargs={
                'host': qr_config['host'],
                'port': qr_config['port'],
                'hand': hand,
                'productcount_address': qr_config['productcount_address'],
            },
            daemon=True,
        ).start()

def send_clear_to_PLC():
    PLC_send_clear_address = CONFIGURATION["SEND_CLEAR_ADDRESS"]
    try:
        if ClientPlc.connect():
            result = ClientPlc.write_register(PLC_send_clear_address, 1)
            if not result.isError():
                logger.info("Send clear to PLC successfully!")
                return True
            else:
                logger.error(f"Failed to send clear to PLC.")
        else:
            logger.error("PLC Could not connect to plc.Failed to send clear to PLC.")
            return False
    except Exception as e:
            logger.error(f"Failed to send clear to PLC. return {e}")
            return False

boarddict = dict(CONFIGURATION["cameraToBoard"])
saveFirstTimeData = OrderedDict()
saveLastTimeData = OrderedDict()
timecounts = [0 for _ in range(len(CONFIGURATION["timeIntervalList"]))]

@app.post('/colect_productcount')
async def post_colect_productcount(
    ProductCountMsg: schemas.ProductCountMsg
    ):
    global saveFirstTimeData
    global saveLastTimeData
    global boarddict
    global timecounts
    ipc = int(ProductCountMsg.IPC)-1
    boardId = int(ProductCountMsg.board)
    camId = int(CONFIGURATION['UISetting']['common']['computerToCamera'][ipc][int(boardId)][3:])+1
    productcount = ProductCountMsg.productCount
    captureImageTime = int(ProductCountMsg.captureImageTime)
    boardId = int(get_real_boardId(camId, boarddict))
    result = False
    curtime = datetime.now()
    preboard = [0 for _ in range(len(boarddict))]
    lock.acquire()
    logger.info("IPC:{}, Time:{}, Board:{}, CamID:{}, Productcount:{}, CaptureImageTime:{}".format(ipc+1, curtime, boardId, camId, productcount, captureImageTime))
    try:
        if captureImageTime==int(CONFIGURATION['UISetting']['operation']['cameraCaptureTimes']['CAM'+str(camId-1)]):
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
                        timecounts = [0 for _ in range(len(CONFIGURATION["timeIntervalList"]))]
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
    defect_dict = CONFIGURATION['UISetting']['common']['DetectorToCategory']
    for information in new_defect_informations:
        defect_information = dict()
        ipc = int(information[0][-1])-1
        boardId = information[2]
        camId = int(CONFIGURATION['UISetting']['common']['computerToCamera'][ipc][int(boardId)][3:])
        productcount = information[3]
        offset_no = int(defect_dict[camId][int(information[4]) - 2][len('defect'):])
        defect_no = ipc * PC_DEFECT_NUM + offset_no
        defect_information["type"] = label_dict.get(f'defect{defect_no}')
        defect_information["region"] = suface_dict.get(str(camId))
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
        productcount_address: Optional[int] = None
    ):
    """
    简单的TCP服务器，单连接处理
    """
    global QRcodeDict
    global QRcodeHandDict
    global isClearDict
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
            # print(f"收到消息: {data}")
            plc_read_success = False
            for retry_index in range(QR_PLC_READ_MAX_RETRIES):
                try:
                    if ClientPlc.connect():
                        read_result=ClientPlc.read_holding_registers(
                            productcount_address or QR_PRODUCTCOUNT_ADDRESS, 1
                        )
                        if not read_result.isError():
                            qr_productcount=str(read_result.registers[0])
                            # logger.info(f"PLC qr productcount ID: {qr_productcount}, qr code:{data}")
                            lock.acquire()
                            QRcodeDict[qr_productcount] = data
                            QRcodeHandDict[qr_productcount] = {
                                'hand': hand,
                                'qrcode': data,
                                'productcountID': qr_productcount,
                                'receivedAt': datetime.now(),
                            }
                            MESProductData[qr_productcount] = query_mes_for_product(
                                data, hand, qr_productcount
                            )
                            lock.release()
                            logger.info(f"TCP {hand} qr productcount ID: {qr_productcount}, qr code:{QRcodeDict[qr_productcount]}")
                            logger.info(
                                f"MES query placeholder stored for productcount:{qr_productcount}, "
                                f"hand:{hand}"
                            )
                            plc_read_success = True
                            break
                        logger.warning(
                            f"PLC read QR productcount failed, "
                            f"retry:{retry_index + 1}/{QR_PLC_READ_MAX_RETRIES}, "
                            f"result:{read_result}"
                        )
                    else:
                        logger.warning(
                            f"PLC Could not connect for QR productcount, "
                            f"retry:{retry_index + 1}/{QR_PLC_READ_MAX_RETRIES}"
                        )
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
            while len(isClearDict)>save_data_length:
                lock.acquire()
                isClearDict.popitem(last = False)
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
    uvicorn.run(app=app, host=CONFIGURATION["PC1_IP"], port=9010)
