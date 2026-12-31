"""Phone lines and CRM connections: the settings that put voice agents on a
real phone system and in step with the business's CRM. Keys and passwords
go in but never come back out."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from .. import models
from ..database import CrmConnection, PhoneLine, get_db
from ..services import crm, phone_lines, voice_agent as core

router = APIRouter(tags=["voice-agent"])


def _row_or_404(model, row_id: str, what: str, db: Session):
    row = db.query(model).filter(model.id == row_id).first()
    if row is None:
        raise HTTPException(status_code=404, detail=f"{what} not found")
    return row


# ── Phone lines ────────────────────────────────────────────────────────


@router.get("/phone-lines", response_model=list[models.PhoneLineResponse])
async def list_phone_lines(db: Session = Depends(get_db)):
    return [phone_lines.to_response(row) for row in db.query(PhoneLine).order_by(PhoneLine.name).all()]


@router.post("/phone-lines", response_model=models.PhoneLineResponse)
async def create_phone_line(data: models.PhoneLineCreate, db: Session = Depends(get_db)):
    """Add a line and start connecting to it. Poll the list for its state."""
    try:
        return phone_lines.to_response(await phone_lines.save(data, db))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.put("/phone-lines/{line_id}", response_model=models.PhoneLineResponse)
async def update_phone_line(line_id: str, data: models.PhoneLineUpdate, db: Session = Depends(get_db)):
    """Change a line. Changing how it connects drops the calls on it."""
    row = _row_or_404(PhoneLine, line_id, "Phone line", db)
    try:
        return phone_lines.to_response(await phone_lines.save(data, db, row))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.delete("/phone-lines/{line_id}")
async def delete_phone_line(line_id: str, db: Session = Depends(get_db)):
    row = _row_or_404(PhoneLine, line_id, "Phone line", db)
    try:
        await phone_lines.delete(row, db)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    return {"message": "Phone line deleted"}


@router.post("/phone-lines/{line_id}/reconnect", response_model=models.PhoneLineResponse)
async def reconnect_phone_line(line_id: str, db: Session = Depends(get_db)):
    row = _row_or_404(PhoneLine, line_id, "Phone line", db)
    await phone_lines.restart(line_id)
    return phone_lines.to_response(row)


# ── CRM connections ────────────────────────────────────────────────────


@router.get("/crm-connections", response_model=list[models.CrmConnectionResponse])
async def list_crm_connections(db: Session = Depends(get_db)):
    return [crm.to_response(c, db) for c in db.query(CrmConnection).order_by(CrmConnection.name).all()]


@router.post("/crm-connections", response_model=models.CrmConnectionResponse)
async def create_crm_connection(data: models.CrmConnectionCreate, db: Session = Depends(get_db)):
    try:
        return crm.to_response(crm.save(data, db), db)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.put("/crm-connections/{connection_id}", response_model=models.CrmConnectionResponse)
async def update_crm_connection(connection_id: str, data: models.CrmConnectionUpdate, db: Session = Depends(get_db)):
    conn = _row_or_404(CrmConnection, connection_id, "CRM connection", db)
    try:
        return crm.to_response(crm.save(data, db, conn), db)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.delete("/crm-connections/{connection_id}")
async def delete_crm_connection(connection_id: str, db: Session = Depends(get_db)):
    conn = _row_or_404(CrmConnection, connection_id, "CRM connection", db)
    try:
        crm.delete(conn, db)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    return {"message": "CRM connection deleted"}


@router.post("/crm-connections/{connection_id}/test", response_model=models.CrmTestResponse)
async def check_crm_connection(connection_id: str, db: Session = Depends(get_db)):
    return await crm.test(_row_or_404(CrmConnection, connection_id, "CRM connection", db), db)


@router.post("/crm-connections/{connection_id}/retry")
async def retry_crm_deliveries(connection_id: str, db: Session = Depends(get_db)):
    """Send every undelivered call result again, now."""
    _row_or_404(CrmConnection, connection_id, "CRM connection", db)
    return {"queued": crm.retry_failed(connection_id, db)}


@router.post("/agents/{agent_id}/crm/sync", response_model=models.CrmSyncResponse)
async def sync_crm_leads(agent_id: str, db: Session = Depends(get_db)):
    """Fetch the CRM's current call list for this agent."""
    agent = core.get_agent(agent_id, db)
    if agent is None:
        raise HTTPException(status_code=404, detail="Agent not found")
    try:
        return await crm.sync_leads(agent, db)
    except crm.CrmError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e
