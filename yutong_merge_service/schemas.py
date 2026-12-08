from pydantic import BaseModel
from typing import List

class StartRunPostData(BaseModel):
    run: int


class SetCurrentProdData(BaseModel):
    prod: str

class SignalMsg(BaseModel):
    ipc: str
    boardId: str
    logicId: str
    result: str
    productcount: str
    mes: str
    totalNums: str
    NGNums: str
    defects: str

class SetCurrentLotData(BaseModel):
    lot: str

class ContextMenuAction(BaseModel):
    func: str

class ProductCountMsg(BaseModel):
    IPC: str
    board: str
    logicId: str
    productCount: str
    captureImageTime: str

class DefectInformations(BaseModel):
    defectInformations: List[List[str]]
