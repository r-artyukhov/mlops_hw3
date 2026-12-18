from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Empty(Strict):
    pass


class Search(Strict):
    query: str = Field(min_length=1, max_length=2000)


class Service(Strict):
    service_id: Literal["upload", "auth", "search"]


class Ticket(Strict):
    ticket_id: str = Field(pattern=r"^T[\w-]{1,80}$")


class TicketContent(Service):
    subject: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=4000)
    priority: Literal["P1", "P2", "P3"] = "P3"


class CreateTicket(TicketContent):
    proposal_id: str = Field(min_length=1, max_length=100)
    idempotency_key: str = Field(min_length=1, max_length=100)


class Message(Strict):
    text: str = Field(min_length=1, max_length=6000)
    idempotency_key: str = Field(min_length=1, max_length=100)


class Confirm(Strict):
    idempotency_key: str = Field(min_length=1, max_length=100)


class MemoryInput(Strict):
    value: str = Field(min_length=1, max_length=2000)


class Action(Strict):
    tool: str
    arguments: dict


class AccountResult(Strict):
    tenant_id: str
    name: str
    plan: str
    region: str
    storage_used_gib: int
    storage_limit_gib: int


class StatusResult(Service):
    region: str
    status: str
    incident_id: str | None
    description: str


class TicketResult(TicketContent):
    ticket_id: str
    user_id: str
    tenant_id: str
    status: str


class SourceResult(Strict):
    document_id: str
    version: int
    chunk_id: int
    title: str
    text: str
    score: float
    start: int
    index_version: str


class ProposalResult(Strict):
    proposal_id: str
    content: TicketContent
    confirmation_required: Literal[True]


TOOLS = {"search_knowledge": Search, "get_account": Empty, "get_service_status": Service,
         "get_ticket": Ticket, "prepare_ticket": TicketContent, "create_ticket": CreateTicket}
RESULTS = {"get_account": AccountResult, "get_service_status": StatusResult,
           "get_ticket": TicketResult, "create_ticket": TicketResult}


def model_tools():
    descriptions = {
        "search_knowledge": "Найти правила, лимиты, инструкции и документы NimbusDesk. Обязательно для вопросов о размерах файлов, возможностях тарифа и поддерживаемых ОС. Не сообщает текущий тариф организации.",
        "get_account": "Получить фактический текущий тариф, регион и квоту своей организации. Обязательно при вопросе о своём тарифе, даже если он указан в памяти. Не нужно для общего вопроса о правилах названного тарифа.",
        "get_service_status": "Получить актуальный статус сервиса. Нужно для вопроса о текущем сбое, но не для общего вопроса о допустимом размере файла.",
        "get_ticket": "Получить актуальное состояние конкретного обращения по его идентификатору с проверкой доступа.",
        "prepare_ticket": "Подготовить предложение обращения, только если пользователь явно просит создать или подготовить обращение. Ничего не создаёт без отдельного подтверждения.",
    }
    return [{"type": "function", "function": {"name": name, "description": description,
             "parameters": TOOLS[name].model_json_schema()}} for name, description in descriptions.items()]
