import sqlite3
import json
from datetime import datetime, timedelta
from threading import Lock
from uuid import uuid4

class DataBase:
    m_database_file:str = "./data.db"
    m_last_error = ""
    m_database_lock = Lock()
    m_defect_retention_days = 365
    m_defect_cleanup_interval_seconds = 24 * 60 * 60
    m_last_defect_cleanup_timestamp = 0.0

    class MesRunStateData:
        def __init__(self, id = 0, startime = 0, total_num = 0, prod_no = 0):
            self.id = id                     # 索引
            self.start_timestamp = startime  # 记录mes上传的起始时间 (unix时间戳)
            self.last_total_num = total_num  # 记录上次刷新的产品总数，当与当前的总数不一致时，则需要上传mes数据
            self.last_prod_idx = prod_no     # 记录mes数据该从哪个产品编号开始上传

    def __init__(self) -> None:
        self.m_db_opened = False
        try:
            self.m_connect = sqlite3.connect(self.m_database_file, check_same_thread=False)
            self.m_cursor = self.m_connect.cursor()
            self.m_db_opened = True
        except sqlite3.Error as e:
            print(f'sql error occurred: {e}')
            return
    
    def __del__(self) -> None:
        if self.m_db_opened:
            self.m_cursor.close()
            self.m_connect.close()
    
    def execute_sql(self, sql: str) -> bool:
        if not self.m_db_opened:
            return False
        self.m_database_lock.acquire()
        try:
            self.m_cursor.execute(sql)
            self.m_connect.commit()
        except sqlite3.Error as e:
            print(f'sql error occurred: {e}')
            self.m_last_error = f'{e}'
            return False
        except Exception as e:
            self.m_last_error = f'{e}'
            return False
        finally:
            self.m_database_lock.release()
        self.m_last_error = ''
        return True

    def _datetime_to_str(self, value) -> str:
        if isinstance(value, datetime):
            return value.strftime('%Y-%m-%d %H:%M:%S.%f')
        if value is None:
            return ''
        return str(value)

    def _defect_information_table_sql(self, table_name: str) -> str:
        return f'''
        CREATE TABLE IF NOT EXISTS {table_name} (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            record_key TEXT NOT NULL UNIQUE,
            productcount_id TEXT NOT NULL,
            qrcode TEXT,
            record_time TEXT,
            defects TEXT,
            is_rejected INTEGER NOT NULL DEFAULT 0,
            reject_productcount_id TEXT,
            reject_time TEXT,
            reject_source TEXT,
            ok_bool INTEGER,
            final_result TEXT,
            merge_msg INTEGER,
            plc_write_success INTEGER NOT NULL DEFAULT 0,
            plc_write_time TEXT,
            plc_eliminate_flag INTEGER NOT NULL DEFAULT 0,
            plc_eliminate_productcount_id TEXT,
            plc_eliminate_time TEXT,
            first_event_time TEXT NOT NULL,
            last_event_time TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        '''

    def init_defect_information_table(self) -> bool:
        if not self.m_db_opened:
            return False
        if not self.execute_sql(
                self._defect_information_table_sql('defect_information_records')
            ):
            return False
        if not self._ensure_defect_information_columns():
            return False
        if self._defect_information_table_requires_rebuild():
            if not self._rebuild_defect_information_table():
                return False
        index_sql_list = [
            '''
            CREATE INDEX IF NOT EXISTS idx_defect_information_records_record_time
            ON defect_information_records(record_time)
            ''',
            '''
            CREATE INDEX IF NOT EXISTS idx_defect_information_records_product_event
            ON defect_information_records(productcount_id, last_event_time)
            ''',
            '''
            CREATE INDEX IF NOT EXISTS idx_defect_information_records_pending_eliminate
            ON defect_information_records(
                productcount_id, final_result, plc_eliminate_flag, plc_write_time
            )
            ''',
        ]
        if not all(self.execute_sql(sql) for sql in index_sql_list):
            return False
        return self.cleanup_old_defect_information_records(force=True)

    def _ensure_defect_information_columns(self) -> bool:
        columns = {
            'ok_bool': 'INTEGER',
            'final_result': 'TEXT',
            'merge_msg': 'INTEGER',
            'plc_write_success': 'INTEGER NOT NULL DEFAULT 0',
            'plc_write_time': 'TEXT',
            'plc_eliminate_flag': 'INTEGER NOT NULL DEFAULT 0',
            'plc_eliminate_productcount_id': 'TEXT',
            'plc_eliminate_time': 'TEXT',
            'record_key': 'TEXT',
            'first_event_time': 'TEXT',
            'last_event_time': 'TEXT',
        }
        self.m_database_lock.acquire()
        try:
            self.m_cursor.execute('PRAGMA table_info(defect_information_records)')
            existing_columns = {row[1] for row in self.m_cursor.fetchall()}
            for column, column_type in columns.items():
                if column in existing_columns:
                    continue
                self.m_cursor.execute(
                    f'ALTER TABLE defect_information_records ADD COLUMN {column} {column_type}'
                )
            self.m_connect.commit()
        except sqlite3.Error as e:
            print(f'sql error occurred: {e}')
            self.m_last_error = f'{e}'
            return False
        finally:
            self.m_database_lock.release()
        self.m_last_error = ''
        return True

    def _defect_information_table_requires_rebuild(self) -> bool:
        self.m_database_lock.acquire()
        try:
            self.m_cursor.execute('PRAGMA table_info(defect_information_records)')
            columns = {row[1]: row for row in self.m_cursor.fetchall()}
            if not columns.get('record_key') or not columns['record_key'][3]:
                return True
            if not columns.get('first_event_time') or not columns['first_event_time'][3]:
                return True
            if not columns.get('last_event_time') or not columns['last_event_time'][3]:
                return True

            self.m_cursor.execute('PRAGMA index_list(defect_information_records)')
            has_record_key_unique_index = False
            for index_row in self.m_cursor.fetchall():
                if not index_row[2]:
                    continue
                index_name = index_row[1].replace("'", "''")
                self.m_cursor.execute(f"PRAGMA index_info('{index_name}')")
                index_columns = [row[2] for row in self.m_cursor.fetchall()]
                if index_columns == ['productcount_id']:
                    return True
                if index_columns == ['record_key']:
                    has_record_key_unique_index = True
            return not has_record_key_unique_index
        except sqlite3.Error as e:
            self.m_last_error = f'{e}'
            return True
        finally:
            self.m_database_lock.release()

    def _rebuild_defect_information_table(self) -> bool:
        old_table_name = 'defect_information_records_legacy'
        self.m_database_lock.acquire()
        try:
            self.m_cursor.execute('BEGIN IMMEDIATE')
            self.m_cursor.execute(f'DROP TABLE IF EXISTS {old_table_name}')
            self.m_cursor.execute(
                f'ALTER TABLE defect_information_records RENAME TO {old_table_name}'
            )
            self.m_cursor.execute(
                self._defect_information_table_sql('defect_information_records')
            )
            self.m_cursor.execute(
                f'''
                INSERT INTO defect_information_records (
                    id, record_key, productcount_id, qrcode, record_time, defects,
                    is_rejected, reject_productcount_id, reject_time, reject_source,
                    ok_bool, final_result, merge_msg, plc_write_success, plc_write_time,
                    plc_eliminate_flag, plc_eliminate_productcount_id, plc_eliminate_time,
                    first_event_time, last_event_time, created_at, updated_at
                )
                SELECT
                    id,
                    COALESCE(
                        NULLIF(record_key, ''),
                        'legacy-' || id || '-' || lower(hex(randomblob(8)))
                    ),
                    productcount_id, qrcode, record_time, defects,
                    is_rejected, reject_productcount_id, reject_time, reject_source,
                    ok_bool, final_result, merge_msg, plc_write_success, plc_write_time,
                    plc_eliminate_flag, plc_eliminate_productcount_id, plc_eliminate_time,
                    COALESCE(
                        NULLIF(first_event_time, ''), NULLIF(plc_write_time, ''),
                        NULLIF(record_time, ''), NULLIF(plc_eliminate_time, ''),
                        NULLIF(reject_time, ''), created_at
                    ),
                    COALESCE(
                        NULLIF(last_event_time, ''), NULLIF(plc_eliminate_time, ''),
                        NULLIF(reject_time, ''), NULLIF(record_time, ''),
                        NULLIF(plc_write_time, ''), updated_at, created_at
                    ),
                    created_at, updated_at
                FROM {old_table_name}
                '''
            )
            self.m_cursor.execute(f'DROP TABLE {old_table_name}')
            self.m_connect.commit()
        except sqlite3.Error as e:
            self.m_connect.rollback()
            print(f'sql error occurred: {e}')
            self.m_last_error = f'{e}'
            return False
        finally:
            self.m_database_lock.release()
        self.m_last_error = ''
        return True

    def cleanup_old_defect_information_records(
            self,
            retention_days: int = None,
            force: bool = False
        ) -> bool:
        if not self.m_db_opened:
            return False
        if retention_days is None:
            retention_days = self.m_defect_retention_days
        if retention_days <= 0:
            return True

        now = datetime.now()
        now_timestamp = now.timestamp()
        if not force and (
                now_timestamp - self.m_last_defect_cleanup_timestamp
                < self.m_defect_cleanup_interval_seconds
            ):
            return True

        cutoff_time = (now - timedelta(days=retention_days)).strftime('%Y-%m-%d %H:%M:%S.%f')
        self.m_database_lock.acquire()
        try:
            self.m_cursor.execute(
                '''
                DELETE FROM defect_information_records
                WHERE COALESCE(
                    NULLIF(last_event_time, ''),
                    NULLIF(record_time, ''),
                    NULLIF(plc_eliminate_time, ''),
                    NULLIF(plc_write_time, ''),
                    NULLIF(reject_time, ''),
                    created_at
                ) < ?
                ''',
                (cutoff_time,)
            )
            self.m_connect.commit()
            self.m_last_defect_cleanup_timestamp = now_timestamp
        except sqlite3.Error as e:
            print(f'sql error occurred: {e}')
            self.m_last_error = f'{e}'
            return False
        finally:
            self.m_database_lock.release()
        self.m_last_error = ''
        return True

    def save_defect_information_record(self, data: dict) -> bool:
        if not self.m_db_opened:
            return False
        self.cleanup_old_defect_information_records()

        productcount_id = str(data.get('productcountID') or data.get('productcoutID') or '')
        if productcount_id in ('', '0', '-1'):
            self.m_last_error = ''
            return True

        try:
            if int(productcount_id) <= 0:
                self.m_last_error = ''
                return True
        except ValueError:
            self.m_last_error = 'productcountID must be a number'
            return False

        record_key = str(data.get('recordKey') or uuid4().hex)
        event_time_value = (
            data.get('eventTime') or data.get('plcWriteTime') or data.get('datetime')
            or data.get('plcEliminateTime') or data.get('rejectDatetime')
            or datetime.now()
        )
        event_time = self._datetime_to_str(event_time_value)

        has_qrcode = 'qrcode' in data
        has_datetime = 'datetime' in data
        has_defects = 'defects' in data
        qrcode = data.get('qrcode') if has_qrcode else None
        record_time = self._datetime_to_str(data.get('datetime')) if has_datetime else None
        defects = json.dumps(data.get('defects'), ensure_ascii=False) if has_defects else None
        ok_bool = data.get('okBool')
        ok_bool_value = None if ok_bool is None else (1 if ok_bool else 0)
        final_result = data.get('finalResult')
        if final_result is None and ok_bool is not None:
            final_result = 'OK' if ok_bool else 'NG'
        merge_msg = data.get('mergeMsg')
        plc_write_success = 1 if data.get('plcWriteSuccess') else 0
        plc_write_time = self._datetime_to_str(data.get('plcWriteTime')) if data.get('plcWriteTime') else None
        plc_eliminate_flag = 1 if data.get('plcEliminateFlag') else 0
        plc_eliminate_productcount_id = data.get('plcEliminateProductcountID')
        plc_eliminate_time = self._datetime_to_str(data.get('plcEliminateTime')) if data.get('plcEliminateTime') else None
        is_rejected = 1 if (data.get('isRejected') or final_result == 'NG') else 0
        reject_productcount_id = data.get('rejectProductcountID') or (productcount_id if is_rejected else None)
        reject_time = self._datetime_to_str(data.get('rejectDatetime')) if data.get('rejectDatetime') else plc_write_time
        reject_source = data.get('rejectSource') or ('PLC_RESULT' if is_rejected and final_result == 'NG' else None)

        self.m_database_lock.acquire()
        try:
            self.m_cursor.execute(
                'SELECT id, qrcode, record_time, defects, '
                'is_rejected, reject_productcount_id, reject_time, reject_source, '
                'ok_bool, final_result, merge_msg, plc_write_success, plc_write_time, '
                'plc_eliminate_flag, plc_eliminate_productcount_id, plc_eliminate_time, '
                'last_event_time '
                'FROM defect_information_records WHERE record_key = ?',
                (record_key,)
            )
            row = self.m_cursor.fetchone()
            if row:
                self.m_cursor.execute(
                    '''
                    UPDATE defect_information_records
                    SET qrcode = ?,
                        record_time = ?,
                        defects = ?,
                        is_rejected = ?,
                        reject_productcount_id = ?,
                        reject_time = ?,
                        reject_source = ?,
                        ok_bool = ?,
                        final_result = ?,
                        merge_msg = ?,
                        plc_write_success = ?,
                        plc_write_time = ?,
                        plc_eliminate_flag = ?,
                        plc_eliminate_productcount_id = ?,
                        plc_eliminate_time = ?,
                        last_event_time = ?,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE record_key = ?
                    ''',
                    (
                        qrcode if has_qrcode else row[1],
                        record_time if has_datetime else row[2],
                        defects if has_defects else row[3],
                        1 if (is_rejected or row[4]) else 0,
                        reject_productcount_id or row[5],
                        reject_time or row[6],
                        reject_source or row[7],
                        ok_bool_value if ok_bool_value is not None else row[8],
                        final_result or row[9],
                        merge_msg if merge_msg is not None else row[10],
                        1 if (plc_write_success or row[11]) else 0,
                        plc_write_time or row[12],
                        1 if (plc_eliminate_flag or row[13]) else 0,
                        plc_eliminate_productcount_id or row[14],
                        plc_eliminate_time or row[15],
                        max(event_time, row[16] or event_time),
                        record_key,
                    )
                )
            else:
                self.m_cursor.execute(
                    '''
                    INSERT INTO defect_information_records (
                        record_key, productcount_id, qrcode, record_time, defects,
                        is_rejected, reject_productcount_id, reject_time, reject_source,
                        ok_bool, final_result, merge_msg, plc_write_success, plc_write_time,
                        plc_eliminate_flag, plc_eliminate_productcount_id, plc_eliminate_time,
                        first_event_time, last_event_time
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ''',
                    (
                        record_key,
                        productcount_id,
                        qrcode,
                        record_time,
                        defects,
                        is_rejected,
                        reject_productcount_id,
                        reject_time,
                        reject_source,
                        ok_bool_value,
                        final_result,
                        merge_msg,
                        plc_write_success,
                        plc_write_time,
                        plc_eliminate_flag,
                        plc_eliminate_productcount_id,
                        plc_eliminate_time,
                        event_time,
                        event_time,
                    )
                )
            self.m_connect.commit()
        except sqlite3.Error as e:
            print(f'sql error occurred: {e}')
            self.m_last_error = f'{e}'
            return False
        finally:
            self.m_database_lock.release()
        self.m_last_error = ''
        return True

    def get_oldest_pending_elimination_record_key(
            self,
            productcount_id: str,
            not_before=None
        ):
        if not self.m_db_opened:
            return None

        productcount_id = str(productcount_id)
        not_before_value = (
            self._datetime_to_str(not_before) if not_before is not None else None
        )
        self.m_database_lock.acquire()
        try:
            sql = '''
                SELECT record_key
                FROM defect_information_records
                WHERE productcount_id = ?
                  AND final_result = 'NG'
                  AND plc_eliminate_flag = 0
            '''
            params = [productcount_id]
            if not_before_value is not None:
                sql += '''
                  AND COALESCE(plc_write_time, first_event_time) >= ?
                '''
                params.append(not_before_value)
            sql += '''
                ORDER BY COALESCE(plc_write_time, first_event_time) ASC, id ASC
                LIMIT 1
            '''
            self.m_cursor.execute(sql, tuple(params))
            row = self.m_cursor.fetchone()
            self.m_last_error = ''
            return row[0] if row else None
        except sqlite3.Error as e:
            self.m_last_error = f'{e}'
            return None
        finally:
            self.m_database_lock.release()

    def mark_defect_information_rejected(
            self,
            productcount_id: str,
            reject_time=None,
            reject_source: str = 'PLC'
        ) -> bool:
        productcount_id = str(productcount_id)
        reject_time = reject_time or datetime.now()
        return self.save_defect_information_record({
            'productcountID': productcount_id,
            'isRejected': True,
            'rejectProductcountID': productcount_id,
            'rejectDatetime': reject_time,
            'rejectSource': reject_source,
            'plcEliminateFlag': True,
            'plcEliminateProductcountID': productcount_id,
            'plcEliminateTime': reject_time,
        })

    def mes_state_add(self, state:MesRunStateData)->bool:
        if not self.m_db_opened:
            return False
        sql = f'INSERT INTO mes_state (id, start_timestamp, last_total_num, last_prod_idx) VALUES ({state.id}, {state.start_timestamp}, {state.last_total_num}, {state.last_prod_idx})'
        self.execute_sql(sql)
        # 获取受影响的行数
        return self.m_cursor.rowcount > 0


    def mes_state_read(self)->list:
        record_list = list()
        if not self.m_db_opened:
            return list()
        sql = 'SELECT * FROM mes_state'
        if not self.execute_sql(sql):
            return {}
        rows = self.m_cursor.fetchall()
        for row in rows:
            state = self.MesRunStateData(row[0], row[1], row[2], row[3])
            record_list.append(state)
        return record_list

    def mes_state_update(self, state:MesRunStateData, index = 0)->bool:
        if not self.m_db_opened:
            return False
        sql = f'UPDATE mes_state SET start_timestamp = {state.start_timestamp}, last_total_num = {state.last_total_num}, last_prod_idx = {state.last_prod_idx} WHERE id = {index}'
        self.execute_sql(sql)
        # 获取受影响的行数
        return self.m_cursor.rowcount > 0

    def get_last_error(self)->str:
        return self.m_last_error
