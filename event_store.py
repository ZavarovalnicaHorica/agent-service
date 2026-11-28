"""Local durable result cache: replay produces the same output event and ID.
Not a distributed exactly-once transaction; consumer must deduplicate by source/id.
"""
import hashlib
import json
import sqlite3
from models import CloudEvent

class EventStore:
    def __init__(self,path='agent_events.sqlite3'):
        self.db=sqlite3.connect(path)
        self.db.execute('CREATE TABLE IF NOT EXISTS events (source TEXT NOT NULL, id TEXT NOT NULL, input_hash TEXT NOT NULL, output TEXT NOT NULL, PRIMARY KEY(source,id))')
        self.db.commit()
    @staticmethod
    def fingerprint(event):
        return hashlib.sha256(json.dumps({'type':event.type,'data':event.data},sort_keys=True,separators=(',',':')).encode()).hexdigest()
    def get(self,event):
        row=self.db.execute('SELECT input_hash, output FROM events WHERE source=? AND id=?',(event.source,event.id)).fetchone()
        if not row: return None
        if row[0]!=self.fingerprint(event): raise ValueError('Event ID reused with different payload')
        return CloudEvent.model_validate_json(row[1])
    def put(self,event,output):
        with self.db:
            self.db.execute('INSERT INTO events VALUES(?,?,?,?)',(event.source,event.id,self.fingerprint(event),output.model_dump_json()))
    def close(self): self.db.close()
