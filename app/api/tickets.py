
import os
import time
from google import genai
from google.genai import types
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.db.session import engine
from app.db.models import Ticket
from app.services.ticket_draft import (
    DraftProvider,
    DraftProviderError,
    TicketNotFoundError,
    generate_ticket_draft,
)

router = APIRouter(prefix="/tickets", tags=["Tickets"])
MAX_PROVIDER_ATTEMPTS = 4
MAX_RETRY_DELAY_SECONDS = 4


def get_db():
    with Session(engine) as db:
        yield db


def get_draft_provider() -> DraftProvider | None:
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        return None

    
    def generate(prompt: str) -> str:
        for attempt in range(MAX_PROVIDER_ATTEMPTS):
            try:
                with genai.Client(
                    api_key=api_key,
                    http_options=types.HttpOptions(
                        retry_options=types.HttpRetryOptions(attempts=1)
                    ),
                ) as client:
                    response = client.interactions.create(
                        model="gemini-3.8-flash",
                        input=prompt,
                        timeout=30,
                    )

                return response.output_text or ""

            except Exception as exc:
                status_code = getattr(exc, "status_code", None)
                if status_code is None:
                    status_code = getattr(exc, "code", None)

                if status_code == 429:
                    raise DraftProviderError(
                        "Gemini rate limit or quota exhausted (HTTP 429)"
                    ) from exc
                if (
                    status_code != 503
                    or attempt == MAX_PROVIDER_ATTEMPTS - 1
                ):
                    raise

                wait_seconds = min(2**attempt, MAX_RETRY_DELAY_SECONDS)

                print(
                    f"Gemini temporarily unavailable. "
                    f"Retrying in {wait_seconds} seconds..."
                )

                time.sleep(wait_seconds)

        return ""


    return generate


class TicketCreate(BaseModel):
    subject: str = Field(min_length=3, max_length=255)
    customer_message: str = Field(min_length=5)


class TicketResponse(BaseModel):
    id: int
    subject: str
    customer_message: str
    status: str

    model_config = {"from_attributes": True}


@router.post("/", response_model=TicketResponse, status_code=201)
def create_ticket(
    ticket_data: TicketCreate,
    db: Session = Depends(get_db),
):
    ticket = Ticket(
        subject=ticket_data.subject,
        customer_message=ticket_data.customer_message,
    )

    try:
        db.add(ticket)
        db.commit()
        db.refresh(ticket)
        return ticket
    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Could not create ticket",
        ) from exc


@router.get("/{ticket_id}", response_model=TicketResponse)
def get_ticket(
    ticket_id: int,
    db: Session = Depends(get_db),
):
    ticket = db.get(Ticket, ticket_id)

    if ticket is None:
        raise HTTPException(
            status_code=404,
            detail="Ticket not found",
        )

    return ticket


@router.post("/{ticket_id}/draft")
def draft_ticket_reply(
    ticket_id: int,
    db: Session = Depends(get_db),
    provider: DraftProvider | None = Depends(get_draft_provider),
):
    try:
        result = generate_ticket_draft(db, ticket_id, provider)
    except TicketNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except DraftProviderError as exc:
        raise HTTPException(
            status_code=502,
            detail="Draft provider failed",
        ) from exc

    if result["status"] == "provider_unavailable":
        return JSONResponse(status_code=503, content=result)

    return result
