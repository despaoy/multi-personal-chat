"""
SQLAlchemy ORM 模型 - 数据库 schema 的单一真相源

使用 SQLAlchemy 2.0 declarative 风格（DeclarativeBase + Mapped + mapped_column）
定义全部 28 张表。本文件作为数据库 schema 的唯一权威定义，供 alembic 迁移
和应用层共享。

字段命名与类型严格对齐 backend/db/pg_database.py 中的 PostgreSQL Core 表定义，
保持原有驼峰/下划线命名风格不做改动。
"""

from typing import Optional

from sqlalchemy import (
    Integer,
    BigInteger,
    Text,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    UniqueConstraint,
    CheckConstraint,
    Index,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import UserDefinedType

from db.auth_revocation_schema import TOKEN_REVOCATION_EXPIRY_INDEX, TOKEN_REVOCATIONS
from db.character_chat_history import HISTORY_NODES, HISTORY_OWNER_INDEX, HISTORY_PATH
from db.character_source_schema import SOURCE_REVOCATIONS


class Base(DeclarativeBase):
    """所有 ORM 模型的声明式基类"""
    pass


# 便于 alembic 引用：target_metadata = models.metadata
metadata = Base.metadata


class CharacterLibraryEntry(Base):
    """An account-owned character with immutable published settings versions."""
    __tablename__ = "character_library"
    id: Mapped[str] = mapped_column(Text, primary_key=True)
    owner_user_id: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    revision: Mapped[int] = mapped_column(Integer, nullable=False)
    source_character_id: Mapped[Optional[str]] = mapped_column(Text)
    source_revision: Mapped[Optional[int]] = mapped_column(Integer)
    share_token: Mapped[Optional[str]] = mapped_column(Text, unique=True)
    shared_revision: Mapped[Optional[int]] = mapped_column(Integer)
    publication_id: Mapped[str | None] = mapped_column(Text)
    sharing_epoch: Mapped[int] = mapped_column(BigInteger, nullable=False, server_default=text("0"))
    source_publication_id: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[str] = mapped_column(Text, nullable=False)
    __table_args__ = (CheckConstraint("revision >= 1", name="ck_character_library_revision"),)


class CharacterPublication(Base):
    """Frozen public settings and an explicitly selected source subset."""
    __tablename__ = "character_publications"
    id: Mapped[str] = mapped_column(Text, primary_key=True)
    character_id: Mapped[str] = mapped_column(Text, nullable=False)
    character_revision: Mapped[int] = mapped_column(Integer, nullable=False)
    corpus_id: Mapped[str | None] = mapped_column(Text)
    settings_json: Mapped[str] = mapped_column(Text, nullable=False)
    sources_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)


class CharacterPublicationCopy(Base):
    """A client retry returns its existing independent copy."""
    __tablename__ = "character_publication_copies"
    owner_user_id: Mapped[str] = mapped_column(Text, primary_key=True)
    request_id: Mapped[str] = mapped_column(Text, primary_key=True)
    publication_id: Mapped[str] = mapped_column(Text, nullable=False)
    character_id: Mapped[str] = mapped_column(Text, nullable=False)


class CharacterSourceUpdateReceipt(Base):
    """Only successful, exact preview confirmations receive a durable receipt."""
    __tablename__ = "character_source_update_receipts"
    owner_user_id: Mapped[str] = mapped_column(Text, primary_key=True)
    character_id: Mapped[str] = mapped_column(Text, primary_key=True)
    preview_id: Mapped[str] = mapped_column(Text, primary_key=True)
    request_json: Mapped[str] = mapped_column(Text, nullable=False)
    result_revision: Mapped[int] = mapped_column(Integer, nullable=False)


class CharacterLibraryVersion(Base):
    """A stable settings snapshot that existing conversations can reference."""
    __tablename__ = "character_library_versions"
    character_id: Mapped[str] = mapped_column(
        Text, ForeignKey("character_library.id", ondelete="CASCADE"), primary_key=True
    )
    revision: Mapped[int] = mapped_column(Integer, primary_key=True)
    settings_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)


class CharacterSourceCorpus(Base):
    """Immutable original-source edition; revocation removes its authority."""
    __tablename__ = "character_source_corpora"
    index_receipt_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    index_status: Mapped[str] = mapped_column(Text, nullable=False, server_default='pending')
    index_attempt: Mapped[int] = mapped_column(Integer, nullable=False, server_default='1')
    id: Mapped[str] = mapped_column(Text, primary_key=True)
    owner_user_id: Mapped[str] = mapped_column(Text, nullable=False)
    character_id: Mapped[str] = mapped_column(Text, ForeignKey("character_library.id", ondelete="CASCADE"), nullable=False)
    character_revision: Mapped[int] = mapped_column(Integer, nullable=False)
    edition_number: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    content_digest: Mapped[str] = mapped_column(Text, nullable=False)
    sources_json: Mapped[str] = mapped_column(Text, nullable=False)
    revoked: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    __table_args__ = (Index("ix_character_source_scope", "owner_user_id", "character_id", "character_revision"),)


class CharacterSourceRevocationReceipt(Base):
    """A revoked edition ID survives restores even if that edition is absent."""
    __tablename__ = SOURCE_REVOCATIONS
    corpus_id: Mapped[str] = mapped_column(Text, primary_key=True)


class CharacterChatSession(Base):
    """A user-owned conversation bound to an immutable character version."""
    __tablename__ = "character_chat_sessions"
    id: Mapped[str] = mapped_column(Text, primary_key=True)
    owner_user_id: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    character_id: Mapped[str] = mapped_column(Text, nullable=False)
    character_revision: Mapped[int] = mapped_column(Integer, nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    revision: Mapped[int] = mapped_column(Integer, nullable=False)
    mode: Mapped[str] = mapped_column(Text, nullable=False)
    source_session_id: Mapped[Optional[str]] = mapped_column(Text)
    source_turn_id: Mapped[Optional[str]] = mapped_column(Text)
    hypothesis: Mapped[str] = mapped_column(Text, nullable=False, server_default="")
    baseline_json: Mapped[str] = mapped_column(Text, nullable=False)
    state_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[str] = mapped_column(Text, nullable=False)
    __table_args__ = (
        Index(HISTORY_OWNER_INDEX, "id", "owner_user_id", unique=True),
        CheckConstraint("revision >= 1", name="ck_character_chat_revision"),
        CheckConstraint("mode IN ('initial','continuation','branch')", name="ck_character_chat_mode"),
    )


class CharacterChatHistoryNode(Base):
    __tablename__ = HISTORY_NODES
    owner_user_id: Mapped[str] = mapped_column(Text, primary_key=True)
    node_key: Mapped[str] = mapped_column(Text, primary_key=True)
    origin_session_id: Mapped[str | None] = mapped_column(Text)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)


class CharacterChatHistoryStep(Base):
    __tablename__ = HISTORY_PATH
    session_id: Mapped[str] = mapped_column(Text, primary_key=True)
    position: Mapped[int] = mapped_column(Integer, primary_key=True)
    owner_user_id: Mapped[str] = mapped_column(Text, nullable=False)
    node_key: Mapped[str] = mapped_column(Text, nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(
            ("session_id", "owner_user_id"), ("character_chat_sessions.id", "character_chat_sessions.owner_user_id"),
        ),
        ForeignKeyConstraint(
            ("owner_user_id", "node_key"), (f"{HISTORY_NODES}.owner_user_id", f"{HISTORY_NODES}.node_key"),
        ),
        Index("ix_character_chat_path_node", "owner_user_id", "node_key"),
    )


class CharacterChatProactivePolicy(Base):
    __tablename__ = "character_chat_proactive_policies"
    session_id: Mapped[str] = mapped_column(Text, ForeignKey("character_chat_sessions.id"), primary_key=True)
    revision: Mapped[int] = mapped_column(Integer, nullable=False)
    enabled: Mapped[int] = mapped_column(Integer, nullable=False)
    cadence_hours: Mapped[int] = mapped_column(Integer, nullable=False)
    timezone: Mapped[str] = mapped_column(Text, nullable=False)
    quiet_start: Mapped[Optional[int]] = mapped_column(Integer)
    quiet_end: Mapped[Optional[int]] = mapped_column(Integer)
    last_sent_at: Mapped[Optional[float]] = mapped_column(Float)
    inactivity_hours: Mapped[Optional[int]] = mapped_column(Integer)
    inactivity_due_at: Mapped[Optional[float]] = mapped_column(Float)
    inactivity_turn_id: Mapped[Optional[str]] = mapped_column(Text)
    inactivity_last_sent_turn_id: Mapped[Optional[str]] = mapped_column(Text)
    __table_args__ = (Index("ix_chat_proactive_inactive_due", "enabled", "inactivity_due_at"),)


class CharacterChatProactiveJob(Base):
    __tablename__ = "character_chat_proactive_jobs"
    event_key: Mapped[str | None] = mapped_column(Text)
    session_id: Mapped[str] = mapped_column(Text, ForeignKey("character_chat_sessions.id"), primary_key=True)
    id: Mapped[str] = mapped_column(Text, primary_key=True)
    policy_revision: Mapped[int] = mapped_column(Integer, nullable=False)
    kind: Mapped[str] = mapped_column(Text, nullable=False)
    topic: Mapped[str] = mapped_column(Text, nullable=False)
    due_at: Mapped[float] = mapped_column(Float, nullable=False)
    next_attempt_at: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    sent_at: Mapped[Optional[float]] = mapped_column(Float)
    content: Mapped[Optional[str]] = mapped_column(Text)
    source_turn_id: Mapped[Optional[str]] = mapped_column(Text)
    __table_args__ = (
        Index("ix_chat_proactive_jobs_ready", "status", "next_attempt_at", "session_id"),
        Index("ix_chat_proactive_inbox", "session_id", "status", "sent_at"),
        Index("ix_chat_proactive_source", "session_id", "source_turn_id"),
    )


class CharacterChatErasureReceipt(Base):
    """Content-free record of a permanently erased session."""
    __tablename__ = "character_chat_erasure_receipts"
    session_id: Mapped[str] = mapped_column(Text, primary_key=True)


class CharacterSharedMemory(Base):
    """Explicit account-private snapshots offered to future conversations."""
    __tablename__ = "character_shared_memories"
    id: Mapped[str] = mapped_column(Text, primary_key=True)
    owner_user_id: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    source_session_id: Mapped[str] = mapped_column(Text, nullable=False)
    source_memory_id: Mapped[str] = mapped_column(Text, nullable=False)
    memory_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    __table_args__ = (UniqueConstraint("source_session_id", "source_memory_id", name="uq_character_shared_source"),)


class CharacterChatGeneration(Base):
    """Durable request identity and a fenced generation attempt."""
    __tablename__ = "character_chat_generations"
    session_id: Mapped[str] = mapped_column(Text, ForeignKey("character_chat_sessions.id"), primary_key=True)
    request_id: Mapped[str] = mapped_column(Text, primary_key=True)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    request_revision: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    status: Mapped[str] = mapped_column(Text, nullable=False)
    lease_token: Mapped[str] = mapped_column(Text, nullable=False)
    lease_until: Mapped[float] = mapped_column(Float, nullable=False)
    attempt: Mapped[int] = mapped_column(Integer, nullable=False)
    turn_id: Mapped[Optional[str]] = mapped_column(Text)
    error_code: Mapped[Optional[str]] = mapped_column(Text)
    draft_text: Mapped[str] = mapped_column(Text, nullable=False, server_default="")
    draft_revision: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    __table_args__ = (CheckConstraint("status IN ('running','completed','failed')", name="ck_chat_generation_status"),)


class MemoryVectorType(UserDefinedType):
    cache_ok = True

    def get_col_spec(self, **kw):
        return "vector"


class CharacterChatMemoryVector(Base):
    """Derived vectors; session revision and memory content remain the authority."""
    __tablename__ = "character_chat_memory_vectors"
    session_id: Mapped[str] = mapped_column(Text, ForeignKey("character_chat_sessions.id", ondelete="CASCADE"), primary_key=True)
    memory_id: Mapped[str] = mapped_column(Text, primary_key=True)
    model_id: Mapped[str] = mapped_column(Text, nullable=False)
    dimensions: Mapped[int] = mapped_column(Integer, nullable=False)
    session_revision: Mapped[int] = mapped_column(Integer, nullable=False)
    content_digest: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[str] = mapped_column(MemoryVectorType().with_variant(Text(), "sqlite"), nullable=False)


class CharacterChatEnrichmentJob(Base):
    """Outbox references only; workflow history need not contain private dialogue."""
    __tablename__ = "character_chat_enrichment_jobs"
    turn_id: Mapped[str] = mapped_column(Text, ForeignKey("character_chat_turns.id"), primary_key=True)
    session_id: Mapped[str] = mapped_column(Text, nullable=False)
    expected_revision: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default="pending")
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    __table_args__ = (CheckConstraint("status IN ('pending','submitted','completed','superseded','failed')", name="ck_chat_enrichment_status"),)


class CharacterChatEvidence(Base):
    """Answer-used evidence captured with the turn, not regenerated on display."""
    __tablename__ = "character_chat_evidence"
    turn_id: Mapped[str] = mapped_column(Text, ForeignKey("character_chat_turns.id"), primary_key=True)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)


class CharacterChatTurn(Base):
    """One complete generated turn, including the state needed to rewind it."""
    __tablename__ = "character_chat_turns"
    id: Mapped[str] = mapped_column(Text, primary_key=True)
    session_id: Mapped[str] = mapped_column(Text, ForeignKey("character_chat_sessions.id"), nullable=False)
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    request_id: Mapped[str] = mapped_column(Text, nullable=False)
    request_revision: Mapped[int] = mapped_column(Integer, nullable=False)
    replaces_turn_id: Mapped[Optional[str]] = mapped_column(Text)
    input_kind: Mapped[str] = mapped_column(
        Text, CheckConstraint("input_kind IN ('story','author','discussion','source')"), nullable=False, server_default="story"
    )
    message: Mapped[str] = mapped_column(Text, nullable=False)
    reply: Mapped[str] = mapped_column(Text, nullable=False)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    active: Mapped[int] = mapped_column(Integer, nullable=False, server_default="1")
    state_after_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    __table_args__ = (
        UniqueConstraint("session_id", "request_id", name="uq_character_chat_request"),
        UniqueConstraint("session_id", "position", name="uq_character_chat_position"),
        Index("ix_character_chat_turns_history", "session_id", "active", "position"),
    )


# ============================================
# 1. 用户表
# ============================================

class User(Base):
    """用户账号表，存储认证信息与角色（RBAC）"""
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    password_hash: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    role: Mapped[str] = mapped_column(Text, nullable=False, server_default="user")


class AuthTokenRevocation(Base):
    __tablename__ = TOKEN_REVOCATIONS
    jti: Mapped[str] = mapped_column(Text, primary_key=True)
    expires_at: Mapped[int] = mapped_column(BigInteger, nullable=False)
    __table_args__ = (Index(TOKEN_REVOCATION_EXPIRY_INDEX, "expires_at"),)


# ============================================
# 2. API Key 表（统一访问控制）
# ============================================

class ApiKey(Base):
    """托管 API Key，统一存主数据库（SQLite/PostgreSQL）"""
    __tablename__ = "api_keys"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    key_hash: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    key_prefix: Mapped[str] = mapped_column(Text, nullable=False)
    role: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text)
    created_at: Mapped[float] = mapped_column(Float, nullable=False)
    revoked_at: Mapped[Optional[float]] = mapped_column(Float)
    last_used_at: Mapped[Optional[float]] = mapped_column(Float)
    is_active: Mapped[int] = mapped_column(Integer, nullable=False, server_default="1")
    rate_limit: Mapped[Optional[int]] = mapped_column(Integer)


# ============================================
# 3. 配置表
# ============================================

class Config(Base):
    """系统配置键值对表"""
    __tablename__ = "config"

    key: Mapped[str] = mapped_column(Text, primary_key=True)
    value: Mapped[str] = mapped_column(Text, nullable=False)


# ============================================
# 3. 消息记录表
# ============================================

class Message(Base):
    """聊天消息记录表，存储用户消息与模型回复"""
    __tablename__ = "messages"
    __table_args__ = (
        Index("idx_messages_session_created", "sessionId", "createdAt"),
        Index("idx_messages_platform_conversation", "platform", "conversationId", "createdAt"),
        Index("idx_messages_source_dedup", "platform", "adapter", "sourceMessageId"),
        Index("idx_messages_created_at", "createdAt"),
        Index("idx_messages_branch", "branchId", "createdAt"),
        Index("idx_messages_private_source", "platform", "adapter", "senderId", "characterId",
              text('"createdAt" DESC'), text('id DESC'),
              sqlite_where=text('"branchId" IS NULL AND "conversationType" IN (\'private\', \'\')'),
              postgresql_where=text('"branchId" IS NULL AND "conversationType" IN (\'private\', \'\')')),
        Index("idx_messages_local_source", "platform", "adapter", "senderId", "characterId",
              "conversationType", "conversationId", text('"createdAt" DESC'), text('id DESC'),
              sqlite_where=text('"branchId" IS NULL'), postgresql_where=text('"branchId" IS NULL')),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sessionType: Mapped[str] = mapped_column(Text, nullable=False)
    sessionId: Mapped[str] = mapped_column(Text, nullable=False)
    sessionName: Mapped[Optional[str]] = mapped_column(Text)
    platform: Mapped[str] = mapped_column(Text, nullable=False, server_default="qq")
    adapter: Mapped[str] = mapped_column(Text, nullable=False, server_default="nonebot")
    conversationId: Mapped[Optional[str]] = mapped_column(Text)
    conversationType: Mapped[Optional[str]] = mapped_column(Text)
    senderId: Mapped[Optional[str]] = mapped_column(Text)
    senderName: Mapped[Optional[str]] = mapped_column(Text)
    sourceMessageId: Mapped[Optional[str]] = mapped_column(Text)
    traceId: Mapped[Optional[str]] = mapped_column(Text)
    userId: Mapped[Optional[str]] = mapped_column(Text)
    userName: Mapped[Optional[str]] = mapped_column(Text)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    reply: Mapped[str] = mapped_column(Text, nullable=False)
    modelName: Mapped[Optional[str]] = mapped_column(Text)
    loraName: Mapped[Optional[str]] = mapped_column(Text)
    characterId: Mapped[Optional[str]] = mapped_column(Text)
    costTime: Mapped[Optional[float]] = mapped_column(Float)
    createdAt: Mapped[str] = mapped_column(Text, nullable=False)
    # 可空叙事分支作用域：NULL 表示正史消息；非空为 narrative_branches.id。
    # 正史读取必须过滤 branchId IS NULL，分支读取必须按具体 branchId 过滤。
    branchId: Mapped[Optional[str]] = mapped_column(Text)


# ============================================
# 4. LoRA 模型表
# ============================================

class Lora(Base):
    """LoRA 适配器模型注册表"""
    __tablename__ = "loras"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default="inactive")
    style: Mapped[Optional[str]] = mapped_column(Text)
    size: Mapped[Optional[str]] = mapped_column(Text)
    trainedSteps: Mapped[Optional[int]] = mapped_column(Integer)
    totalSteps: Mapped[Optional[int]] = mapped_column(Integer)
    createdAt: Mapped[Optional[str]] = mapped_column(Text)


# ============================================
# 5. 知识库表
# ============================================

class KnowledgeBase(Base):
    """知识库注册表"""
    __tablename__ = "knowledge_bases"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    description: Mapped[Optional[str]] = mapped_column(Text, server_default="")
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[str] = mapped_column(Text, nullable=False)


# ============================================
# 6. 知识库文件夹表
# ============================================

class KnowledgeFolder(Base):
    """知识库文件夹，用于组织文档层级"""
    __tablename__ = "knowledge_folders"
    __table_args__ = (
        UniqueConstraint("knowledge_base_id", "name"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    knowledge_base_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("knowledge_bases.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, server_default="")
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[str] = mapped_column(Text, nullable=False)


# ============================================
# 7. 知识库文档表
# ============================================

class KnowledgeDocument(Base):
    """知识库文档内容表"""
    __tablename__ = "knowledge_documents"
    __table_args__ = (
        Index("idx_knowledge_documents_kb_id", "knowledge_base_id"),
        Index("idx_knowledge_documents_folder_id", "folder_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str] = mapped_column(Text, nullable=False, server_default="未分类")
    knowledge_base_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("knowledge_bases.id", ondelete="SET NULL")
    )
    folder_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("knowledge_folders.id", ondelete="SET NULL")
    )
    sourceType: Mapped[str] = mapped_column(Text, nullable=False, server_default="text")
    sourceUrl: Mapped[Optional[str]] = mapped_column(Text)
    fileType: Mapped[Optional[str]] = mapped_column(Text)
    fileSize: Mapped[Optional[int]] = mapped_column(Integer)
    chunkCount: Mapped[Optional[int]] = mapped_column(Integer, server_default="0")
    createdAt: Mapped[str] = mapped_column(Text, nullable=False)
    updatedAt: Mapped[str] = mapped_column(Text, nullable=False)


# ============================================
# 8. 知识库文档分块表
# ============================================

class KnowledgeChunk(Base):
    """知识库文档分块表，embedding 存储 Faiss 向量 ID"""
    __tablename__ = "knowledge_chunks"
    __table_args__ = (
        Index("idx_knowledge_chunks_documentId", "documentId"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    documentId: Mapped[int] = mapped_column(
        Integer, ForeignKey("knowledge_documents.id", ondelete="CASCADE"), nullable=False
    )
    chunkIndex: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[Optional[int]] = mapped_column(BigInteger)
    createdAt: Mapped[str] = mapped_column(Text, nullable=False)


# ============================================
# 9. 用户数据持久化表
# ============================================

class UserData(Base):
    """用户表单数据持久化表（按页面键存储 JSON）"""
    __tablename__ = "user_data"
    __table_args__ = (
        UniqueConstraint("user_id", "page_key"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    page_key: Mapped[str] = mapped_column(Text, nullable=False)
    data_json: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[str] = mapped_column(Text, nullable=False)


# ============================================
# 10. 保存的对话表
# ============================================

class SavedDialogue(Base):
    """已保存的角色对话数据表"""
    __tablename__ = "saved_dialogues"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    character_desc: Mapped[str] = mapped_column(Text, nullable=False)
    style: Mapped[Optional[str]] = mapped_column(Text)
    dialogue_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    dialogues_json: Mapped[str] = mapped_column(Text, nullable=False)
    turn_stats: Mapped[Optional[str]] = mapped_column(Text)
    scene_stats: Mapped[Optional[str]] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[str] = mapped_column(Text, nullable=False)


# ============================================
# 12. Claw 工具表
# ============================================

class ClawTool(Base):
    """自定义 Claw 工具表"""
    __tablename__ = "claw_tools"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    description: Mapped[str] = mapped_column(Text, nullable=False, server_default="")
    code: Mapped[str] = mapped_column(Text, nullable=False, server_default="")
    enabled: Mapped[int] = mapped_column(Integer, nullable=False, server_default="1")
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[str] = mapped_column(Text, nullable=False)


# ============================================
# 13. 集成消息去重表
# ============================================

class IntegrationReceipt(Base):
    """Generation result retained until the gateway acknowledges sending."""

    __tablename__ = "integration_receipts"
    __table_args__ = (Index("idx_integration_receipt_owner", "owner"),)
    receipt_key: Mapped[str] = mapped_column(Text, primary_key=True)
    owner: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    response: Mapped[str] = mapped_column(Text, nullable=False, server_default="")
    expires_at: Mapped[float] = mapped_column(Float, nullable=False)


class IntegrationMessageDedup(Base):
    """集成平台消息去重表"""
    __tablename__ = "integration_message_dedup"

    dedupKey: Mapped[str] = mapped_column(Text, primary_key=True)
    platform: Mapped[str] = mapped_column(Text, nullable=False)
    adapter: Mapped[str] = mapped_column(Text, nullable=False)
    messageId: Mapped[str] = mapped_column(Text, nullable=False)
    createdAt: Mapped[str] = mapped_column(Text, nullable=False)


# ============================================
# 14. 会话聚合表
# ============================================

class Conversation(Base):
    """会话聚合信息表（机器人开关、回复策略等）"""
    __tablename__ = "conversations"
    __table_args__ = (
        UniqueConstraint(
            "platform",
            "conversationId",
            "conversationType",
            name="uq_conversations_platform_conversation",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    platform: Mapped[str] = mapped_column(Text, nullable=False)
    conversationId: Mapped[str] = mapped_column(Text, nullable=False)
    conversationType: Mapped[str] = mapped_column(Text, nullable=False, server_default="private")
    displayName: Mapped[Optional[str]] = mapped_column(Text)
    botEnabled: Mapped[int] = mapped_column(Integer, nullable=False, server_default="1")
    replyPolicy: Mapped[str] = mapped_column(Text, nullable=False, server_default="default")
    createdAt: Mapped[str] = mapped_column(Text, nullable=False)
    updatedAt: Mapped[str] = mapped_column(Text, nullable=False)


# ============================================
# 15. 集成事件表
# ============================================

class IntegrationEvent(Base):
    """集成平台事件记录表（含事件哈希去重）"""
    __tablename__ = "integration_events"
    __table_args__ = (
        UniqueConstraint(
            "platform",
            "adapter",
            "eventHash",
            name="uq_integration_events_platform_hash",
        ),
        Index("idx_integration_events_trace", "traceId"),
        Index("idx_integration_events_platform_created", "platform", "createdAt"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    platform: Mapped[str] = mapped_column(Text, nullable=False)
    adapter: Mapped[str] = mapped_column(Text, nullable=False)
    sourceMessageId: Mapped[Optional[str]] = mapped_column(Text)
    conversationId: Mapped[Optional[str]] = mapped_column(Text)
    conversationType: Mapped[Optional[str]] = mapped_column(Text)
    senderId: Mapped[Optional[str]] = mapped_column(Text)
    eventType: Mapped[str] = mapped_column(Text, nullable=False, server_default="message")
    eventHash: Mapped[str] = mapped_column(Text, nullable=False)
    rawSummary: Mapped[Optional[str]] = mapped_column(Text)
    traceId: Mapped[Optional[str]] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default="received")
    createdAt: Mapped[str] = mapped_column(Text, nullable=False)


# ============================================
# 16. 模型调用记录表
# ============================================

class ModelInvocation(Base):
    """模型调用记录表（含 token 计量与错误类型）"""
    __tablename__ = "model_invocations"
    __table_args__ = (
        Index("idx_model_invocations_trace", "traceId"),
        Index("idx_model_invocations_created", "createdAt"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    traceId: Mapped[Optional[str]] = mapped_column(Text)
    platform: Mapped[str] = mapped_column(Text, nullable=False, server_default="qq")
    conversationId: Mapped[Optional[str]] = mapped_column(Text)
    sessionId: Mapped[Optional[str]] = mapped_column(Text)
    modelName: Mapped[Optional[str]] = mapped_column(Text)
    loraName: Mapped[Optional[str]] = mapped_column(Text)
    costTime: Mapped[Optional[float]] = mapped_column(Float, server_default="0")
    promptTokens: Mapped[Optional[int]] = mapped_column(Integer, server_default="0")
    completionTokens: Mapped[Optional[int]] = mapped_column(Integer, server_default="0")
    totalTokens: Mapped[Optional[int]] = mapped_column(Integer, server_default="0")
    usageSource: Mapped[str] = mapped_column(Text, nullable=False, server_default="legacy_unverified")
    purpose: Mapped[str] = mapped_column(Text, nullable=False, server_default="chat")
    usedRag: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    usedLora: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    errorType: Mapped[Optional[str]] = mapped_column(Text, server_default="")
    createdAt: Mapped[str] = mapped_column(Text, nullable=False)


# ============================================
# 17. 审计日志表
# ============================================

class AuditLog(Base):
    """API 审计日志表"""
    __tablename__ = "audit_logs"
    __table_args__ = (
        Index("idx_audit_logs_timestamp", "timestamp"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[float] = mapped_column(Float, nullable=False)
    api_key_hash: Mapped[str] = mapped_column(Text, nullable=False)
    role: Mapped[str] = mapped_column(Text, nullable=False)
    action: Mapped[str] = mapped_column(Text, nullable=False)
    resource: Mapped[Optional[str]] = mapped_column(Text)
    detail: Mapped[Optional[str]] = mapped_column(Text)
    ip_address: Mapped[Optional[str]] = mapped_column(Text)


# ============================================
# 18. 意图样本表
# ============================================

class IntentSample(Base):
    """意图分类训练样本表"""
    __tablename__ = "intent_samples"
    __table_args__ = (
        Index("idx_intent_samples_kbName", "kbName"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    kbName: Mapped[str] = mapped_column(Text, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    label: Mapped[str] = mapped_column(Text, nullable=False)
    createdAt: Mapped[str] = mapped_column(Text, nullable=False)


# ============================================
# 19. 意图活跃知识库表
# ============================================

class IntentActiveKb(Base):
    """意图路由启用的知识库列表"""
    __tablename__ = "intent_active_kbs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    kbName: Mapped[str] = mapped_column(Text, nullable=False)
    isActive: Mapped[int] = mapped_column(Integer, nullable=False, server_default="1")


# ============================================
# 20. 训练任务表
# ============================================

class TrainingTask(Base):
    """LoRA/训练任务记录表。

    Existing PostgreSQL deployments may still contain ignored legacy columns,
    but the active schema is the same compact contract used by SQLite.
    """
    __tablename__ = "training_tasks"
    __table_args__ = (
        Index("idx_training_tasks_task_id", "task_id", unique=True),
        Index("idx_training_tasks_lora_name", "lora_name"),
        Index("idx_training_tasks_status", "status"),
    )

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    task_id: Mapped[Optional[str]] = mapped_column(Text)
    lora_name: Mapped[str] = mapped_column(Text, nullable=False, server_default="")
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default="pending")
    progress: Mapped[Optional[float]] = mapped_column(Float, server_default="0")
    error_message: Mapped[Optional[str]] = mapped_column(Text, server_default="")
    config_json: Mapped[Optional[str]] = mapped_column(Text, server_default="{}")
    created_at: Mapped[Optional[str]] = mapped_column(Text, server_default="")
    updated_at: Mapped[Optional[str]] = mapped_column(Text, server_default="")


# ============================================
# 21. Gold 评估运行表
# ============================================

class GoldEvalRun(Base):
    """Gold 评估集运行结果表"""
    __tablename__ = "gold_eval_runs"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    run_at: Mapped[str] = mapped_column(Text, nullable=False)
    adapter_name: Mapped[Optional[str]] = mapped_column(Text)
    model_label: Mapped[Optional[str]] = mapped_column(Text)
    total_prompts: Mapped[Optional[int]] = mapped_column(Integer, server_default="0")
    category_breakdown: Mapped[Optional[str]] = mapped_column(Text)
    metrics: Mapped[Optional[str]] = mapped_column(Text)
    config_snapshot: Mapped[Optional[str]] = mapped_column(Text)
    notes: Mapped[Optional[str]] = mapped_column(Text)


# ============================================
# 22. 实验运行表
# ============================================

class ExperimentRun(Base):
    """实验运行记录表"""
    __tablename__ = "experiment_runs"
    __table_args__ = (
        Index("idx_experiment_runs_type", "experiment_type"),
    )

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    experiment_type: Mapped[str] = mapped_column(Text, nullable=False)
    hypothesis: Mapped[Optional[str]] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default="pending")
    started_at: Mapped[str] = mapped_column(Text, nullable=False)
    completed_at: Mapped[Optional[str]] = mapped_column(Text)
    results: Mapped[Optional[str]] = mapped_column(Text)
    config_path: Mapped[Optional[str]] = mapped_column(Text)
    report_path: Mapped[Optional[str]] = mapped_column(Text)


# ============================================
# 23. 检索评估问题表
# ============================================

class RetrievalEvalQuestion(Base):
    """检索评估问题集表"""
    __tablename__ = "retrieval_eval_questions"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    expected_doc_ids: Mapped[Optional[str]] = mapped_column(Text)
    expected_doc_titles: Mapped[Optional[str]] = mapped_column(Text)
    gold_answer: Mapped[Optional[str]] = mapped_column(Text)
    category: Mapped[Optional[str]] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)


# ============================================
# 24. 偏好对表
# ============================================

class PreferencePair(Base):
    """DPO/偏好对齐训练数据表。

    注：Python 属性名使用 metadata_ 以避免与 DeclarativeBase.metadata 冲突，
    数据库列名仍为 "metadata"。
    """
    __tablename__ = "preference_pairs"
    __table_args__ = (
        Index("idx_preference_pairs_status", "review_status"),
    )

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    prompt: Mapped[str] = mapped_column(Text, nullable=False)
    chosen: Mapped[str] = mapped_column(Text, nullable=False)
    rejected: Mapped[str] = mapped_column(Text, nullable=False)
    rubric: Mapped[Optional[str]] = mapped_column(Text)
    annotator: Mapped[Optional[str]] = mapped_column(Text)
    metadata_: Mapped[Optional[str]] = mapped_column("metadata", Text)
    review_status: Mapped[str] = mapped_column(Text, nullable=False, server_default="pending")
    created_at: Mapped[str] = mapped_column(Text, nullable=False)


# ============================================
# 25. 适配器兼容性表
# ============================================

class AdapterCompatibility(Base):
    """LoRA 适配器兼容性检查记录表"""
    __tablename__ = "adapter_compatibility"
    __table_args__ = (
        Index("idx_adapter_compat_name", "adapter_name"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    adapter_name: Mapped[str] = mapped_column(Text, nullable=False)
    checked_at: Mapped[str] = mapped_column(Text, nullable=False)
    compatible: Mapped[int] = mapped_column(Integer, nullable=False)
    checks: Mapped[Optional[str]] = mapped_column(Text)
    warnings: Mapped[Optional[str]] = mapped_column(Text)
    errors: Mapped[Optional[str]] = mapped_column(Text)


# ============================================
# 26. 用户反馈表
# ============================================

class Feedback(Base):
    """用户反馈表（thumbs up/down 等）"""
    __tablename__ = "feedback"
    __table_args__ = (
        Index("idx_feedback_created", "created_at"),
        Index("idx_feedback_trace_id", "trace_id"),
        Index("idx_feedback_message_id", "message_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trace_id: Mapped[Optional[str]] = mapped_column(Text)
    message_id: Mapped[Optional[str]] = mapped_column(Text)
    rating: Mapped[Optional[str]] = mapped_column(Text)
    reason: Mapped[Optional[str]] = mapped_column(Text)
    adapter_name: Mapped[Optional[str]] = mapped_column(Text)
    kb_revision: Mapped[Optional[str]] = mapped_column(Text)
    prompt_version: Mapped[Optional[str]] = mapped_column(Text)
    detail: Mapped[Optional[str]] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)


# ============================================
# 27. 角色关系表
# ============================================

class CharacterRelationship(Base):
    """角色关系表：人物与当前聊天用户的关系状态。

    主键为完整的记忆隔离范围（平台+适配器+发送者+会话类型+会话ID），
    与 character.models.UserScope.memory_scope_key 语义一致：
    私聊按用户隔离，群聊按"群+用户"隔离。
    """
    __tablename__ = "character_relationships"

    character_id: Mapped[str] = mapped_column(Text, primary_key=True)
    platform: Mapped[str] = mapped_column(Text, primary_key=True)
    adapter: Mapped[str] = mapped_column(Text, primary_key=True)
    sender_id: Mapped[str] = mapped_column(Text, primary_key=True)
    conversation_type: Mapped[str] = mapped_column(Text, primary_key=True)
    conversation_id: Mapped[str] = mapped_column(Text, primary_key=True)
    relationship_stage: Mapped[str] = mapped_column(Text, nullable=False)
    preferred_address: Mapped[str] = mapped_column(Text, nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    interaction_count: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[str] = mapped_column(Text, nullable=False)


# ============================================
# 28. 角色长期记忆表
# ============================================

class CharacterMemory(Base):
    """角色长期记忆 claim。

    聊天消息仍是不可变的原始 event；本表保存从 event 提炼出的 claim。
    ``revision=0`` 是旧 ``add_or_update`` 调用的兼容槽，新的写入使用递增
    revision 形成 append-only 版本链。旧记录迁移后默认属于 conversation scope。
    """
    __tablename__ = "character_memories"
    __table_args__ = (
        Index(
            "idx_character_memories_scope",
            "character_id",
            "platform",
            "adapter",
            "sender_id",
            "conversation_type",
            "conversation_id",
        ),
        Index(
            "idx_character_memories_active_lookup",
            "platform",
            "adapter",
            "sender_id",
            "scope_level",
            "status",
            "updated_at",
        ),
        Index("idx_character_memories_parent", "parent_memory_id"),
        Index("idx_character_memories_supersedes", "supersedes_memory_id"),
        UniqueConstraint(
            "character_id",
            "platform",
            "adapter",
            "sender_id",
            "conversation_type",
            "conversation_id",
            "scope_level",
            "memory_key",
            "revision",
            name="uq_character_memory_revision",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    character_id: Mapped[str] = mapped_column(Text, nullable=False)
    platform: Mapped[str] = mapped_column(Text, nullable=False)
    adapter: Mapped[str] = mapped_column(Text, nullable=False)
    sender_id: Mapped[str] = mapped_column(Text, nullable=False)
    conversation_type: Mapped[str] = mapped_column(Text, nullable=False)
    conversation_id: Mapped[str] = mapped_column(Text, nullable=False)
    scope_level: Mapped[str] = mapped_column(Text, nullable=False, server_default="conversation")
    memory_type: Mapped[str] = mapped_column(Text, nullable=False)
    memory_key: Mapped[str] = mapped_column(Text, nullable=False)
    revision: Mapped[int] = mapped_column(Integer, nullable=False, server_default="1")
    relation_type: Mapped[str] = mapped_column(Text, nullable=False, server_default="ADD")
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default="active")
    parent_memory_id: Mapped[Optional[int]] = mapped_column(Integer)
    supersedes_memory_id: Mapped[Optional[int]] = mapped_column(Integer)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    importance: Mapped[float] = mapped_column(Float, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, server_default="1.0")
    source_message_id: Mapped[Optional[str]] = mapped_column(Text)
    source_message_ids_json: Mapped[str] = mapped_column(Text, nullable=False, server_default="[]")
    evidence_json: Mapped[str] = mapped_column(Text, nullable=False, server_default="[]")
    metadata_json: Mapped[str] = mapped_column(Text, nullable=False, server_default="{}")
    valid_from: Mapped[Optional[str]] = mapped_column(Text)
    valid_to: Mapped[Optional[str]] = mapped_column(Text)
    observed_at: Mapped[Optional[str]] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[str] = mapped_column(Text, nullable=False)


# ============================================
# 29. 叙事分支表（正史/反事实分支隔离）
# ============================================


class MemorySourceFence(Base):
    __tablename__ = "memory_source_fences"
    owner_key: Mapped[str] = mapped_column(Text, primary_key=True)
    revoked_before: Mapped[str] = mapped_column(Text, nullable=False)


class MemorySource(Base):
    __tablename__ = "memory_sources"
    __table_args__ = (
        Index("idx_memory_sources_scope", "scope_key", "state", "observed_at", "source_key"),
        CheckConstraint("state IN ('pending', 'recorded', 'revoked')"),
        CheckConstraint("(state = 'recorded' AND body IS NOT NULL AND observed_at IS NOT NULL) "
                        "OR (state <> 'recorded' AND body IS NULL)"),
    )
    source_key: Mapped[str] = mapped_column(Text, primary_key=True)
    owner_key: Mapped[str] = mapped_column(Text, nullable=False)
    scope_key: Mapped[str] = mapped_column(Text, nullable=False)
    source_message_id: Mapped[str] = mapped_column(Text, nullable=False)
    observed_at: Mapped[Optional[str]] = mapped_column(Text)
    body: Mapped[Optional[str]] = mapped_column(Text)
    state: Mapped[str] = mapped_column(Text, nullable=False)
    body_digest: Mapped[str | None] = mapped_column(Text)


class MemorySourceLink(Base):
    __tablename__ = "memory_source_links"
    __table_args__ = (Index("idx_memory_source_links_source", "source_key"),)
    memory_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    source_key: Mapped[str] = mapped_column(Text, primary_key=True)


class MemorySourceTerm(Base):
    __tablename__ = "memory_source_terms"
    __table_args__ = (Index("idx_memory_source_terms_source", "source_key"),)
    scope_key: Mapped[str] = mapped_column(Text, primary_key=True)
    term: Mapped[str] = mapped_column(Text, primary_key=True)
    source_key: Mapped[str] = mapped_column(Text, primary_key=True)


class NarrativeBranch(Base):
    """用户创建的"假如某事没有发生"式剧情分支。

    分支归属 Web 登录用户（owner_user_id），绑定一个角色
    （character_id，即 LoRA 显式映射的人物画像 ID）。正史（canonical）
    不对应任何分支行；分支状态与正史、与其他分支完全隔离。

    revision 是乐观并发版本：归档、确认事实等状态变更必须携带
    读取时的 revision 做 CAS，防止并发生成/确认/归档互相覆盖。
    """

    __tablename__ = "narrative_branches"
    __table_args__ = (
        Index("idx_narrative_branches_owner", "owner_user_id", "status", "updated_at"),
        Index("idx_narrative_branches_character", "character_id"),
    )

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    owner_user_id: Mapped[str] = mapped_column(Text, nullable=False)
    character_id: Mapped[str] = mapped_column(Text, nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    initial_hypothesis: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default="active")
    revision: Mapped[int] = mapped_column(Integer, nullable=False, server_default="1")
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[str] = mapped_column(Text, nullable=False)


class BranchAssertion(Base):
    """分支事实断言：作用域/来源/生命周期三个维度分离。

    - 作用域：branch_id（正史事实不进入本表，仍由只读原作索引提供）；
    - 来源：source_type ∈ user_hypothesis / user_confirmation /
      model_proposal（模型自报的 confidence 不作为生效依据）；
    - 生命周期：status ∈ pending / active / rejected / retracted。

    assertion_kind 至少区分 premise（初始假设，保留原文，不强行拆成
    可靠三元组，无法可靠解析时标记为未结构化前提）/ event / relation /
    derived_claim。subject/predicate/object 允许为空串以承载未结构化
    前提原文（此时 object 保存原文）。
    """

    __tablename__ = "branch_assertions"
    __table_args__ = (
        Index("idx_branch_assertions_branch_status", "branch_id", "status", "updated_at"),
    )

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    branch_id: Mapped[str] = mapped_column(
        Text, ForeignKey("narrative_branches.id", ondelete="CASCADE"), nullable=False
    )
    subject: Mapped[str] = mapped_column(Text, nullable=False, server_default="")
    predicate: Mapped[str] = mapped_column(Text, nullable=False, server_default="")
    object: Mapped[str] = mapped_column(Text, nullable=False, server_default="")
    source_type: Mapped[str] = mapped_column(Text, nullable=False)
    assertion_kind: Mapped[str] = mapped_column(Text, nullable=False, server_default="event")
    source_message_id: Mapped[Optional[str]] = mapped_column(Text)
    source_assertion_ids: Mapped[str] = mapped_column(Text, nullable=False, server_default="[]")
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default="pending")
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[str] = mapped_column(Text, nullable=False)


class BranchState(Base):
    """分支内会话状态：关系阶段、互动计数、分支摘要。

    角色稳定画像跨正史/分支共享；互动次数、关系变化和剧情摘要必须
    分支隔离，因此不写入 character_relationships（正史链路保持不变）。
    """

    __tablename__ = "branch_states"

    branch_id: Mapped[str] = mapped_column(
        Text, ForeignKey("narrative_branches.id", ondelete="CASCADE"), primary_key=True
    )
    relationship_stage: Mapped[str] = mapped_column(Text, nullable=False, server_default="stranger")
    preferred_address: Mapped[str] = mapped_column(Text, nullable=False, server_default="")
    summary: Mapped[str] = mapped_column(Text, nullable=False, server_default="")
    interaction_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[str] = mapped_column(Text, nullable=False)
