"""Hand-written SQL lexer and recursive-descent parser for NovaLake Core.

Supports the core analytical OLAP & lakehouse subset:
  - SELECT (projections, aliases, aggregates, JOIN, WHERE, GROUP BY, ORDER BY, LIMIT, VERSION AS OF)
  - EXPLAIN <select>
  - CREATE TABLE / DROP TABLE / DESCRIBE
  - INSERT INTO ... VALUES (...) / UPDATE ... SET ... WHERE ... / DELETE FROM ... WHERE ...
  - CREATE MATERIALIZED VIEW / REFRESH MATERIALIZED VIEW / DROP MATERIALIZED VIEW
  - SHOW TABLES / SHOW MATERIALIZED VIEWS / SHOW SNAPSHOTS FROM <table>
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


class SQLSyntaxError(ValueError):
    """Raised on invalid or unsupported SQL syntax."""


# ---------------- AST Nodes ----------------

@dataclass
class SelectItem:
    raw: str
    kind: str  # "star", "column", "agg"
    func: str | None = None  # COUNT, SUM, AVG, MIN, MAX
    column: str | None = None  # "*" or "col" or "t.col"
    alias: str | None = None


@dataclass
class Predicate:
    column: str
    op: str  # =, !=, <>, <, <=, >, >=, LIKE, IN
    value: Any  # literal or list[Any] for IN


@dataclass
class JoinClause:
    join_type: str  # INNER, LEFT
    table: str
    alias: str | None
    left_col: str
    right_col: str


@dataclass
class OrderItem:
    column: str
    direction: str = "ASC"  # ASC | DESC


@dataclass
class SelectStmt:
    items: list[SelectItem]
    table: str
    table_alias: str | None = None
    version_as_of: int | None = None
    join: JoinClause | None = None
    where: list[Predicate] = field(default_factory=list)
    group_by: list[str] = field(default_factory=list)
    order_by: list[OrderItem] = field(default_factory=list)
    limit: int | None = None


@dataclass
class ExplainStmt:
    inner: SelectStmt


@dataclass
class CreateTableStmt:
    table: str
    columns: list[tuple[str, str]]  # (name, type)
    primary_key: str | None = None
    partition_by: str | None = None
    if_not_exists: bool = False


@dataclass
class DropTableStmt:
    table: str
    if_exists: bool = False


@dataclass
class InsertStmt:
    table: str
    columns: list[str] | None
    rows: list[list[Any]]


@dataclass
class UpdateStmt:
    table: str
    assignments: dict[str, Any]
    where: list[Predicate] = field(default_factory=list)


@dataclass
class DeleteStmt:
    table: str
    where: list[Predicate] = field(default_factory=list)


@dataclass
class CreateMVStmt:
    name: str
    query: SelectStmt
    query_sql: str


@dataclass
class RefreshMVStmt:
    name: str


@dataclass
class DropMVStmt:
    name: str
    if_exists: bool = False


@dataclass
class ShowStmt:
    target: str  # TABLES | MATERIALIZED_VIEWS | SNAPSHOTS | SEGMENTS
    table: str | None = None


@dataclass
class CompactStmt:
    table: str


@dataclass
class DescribeStmt:
    table: str


# ---------------- Lexer ----------------

_TOKEN_RE = re.compile(
    r"""
    (?P<WS>\s+)
    |(?P<COMMENT>--[^\n]*)
    |(?P<STRING>'(?:''|[^'])*')
    |(?P<NUMBER>-?\d+(?:\.\d+)?)
    |(?P<OP><=|>=|<>|!=|=|<|>|\(|\)|,|\*|\.|;)
    |(?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)
    """,
    re.VERBOSE,
)

AGG_FUNCS = {"COUNT", "SUM", "AVG", "MIN", "MAX"}
KEYWORDS = {
    "SELECT", "FROM", "WHERE", "AND", "GROUP", "BY", "ORDER", "ASC", "DESC",
    "LIMIT", "AS", "JOIN", "INNER", "LEFT", "ON", "VERSION", "OF", "EXPLAIN",
    "CREATE", "TABLE", "IF", "NOT", "EXISTS", "PRIMARY", "KEY", "PARTITION",
    "DROP", "INSERT", "INTO", "VALUES", "UPDATE", "SET", "DELETE", "SHOW",
    "TABLES", "MATERIALIZED", "VIEW", "VIEWS", "REFRESH", "SNAPSHOTS",
    "COMPACT", "SEGMENTS", "DESCRIBE", "DESC", "LIKE", "IN", "TRUE", "FALSE", "NULL",
}


@dataclass(frozen=True)
class Token:
    kind: str  # IDENT, KEYWORD, STRING, NUMBER, OP, EOF
    value: str
    pos: int


def tokenize(sql: str) -> list[Token]:
    tokens: list[Token] = []
    pos = 0
    n = len(sql)
    while pos < n:
        match = _TOKEN_RE.match(sql, pos)
        if not match:
            raise SQLSyntaxError(f"Unexpected character '{sql[pos]}' at position {pos}")
        kind = match.lastgroup
        raw = match.group()
        if kind in ("WS", "COMMENT"):
            pos = match.end()
            continue
        if kind == "IDENT":
            upper = raw.upper()
            tokens.append(Token("KEYWORD" if upper in KEYWORDS else "IDENT", raw, pos))
        else:
            tokens.append(Token(kind or "OP", raw, pos))
        pos = match.end()
    tokens.append(Token("EOF", "", n))
    return tokens


# ---------------- Parser ----------------

class SQLParser:
    def __init__(self, sql: str) -> None:
        self.raw_sql = sql.strip().rstrip(";").strip()
        self.tokens = tokenize(self.raw_sql)
        self.i = 0

    def peek(self, offset: int = 0) -> Token:
        idx = self.i + offset
        return self.tokens[idx] if idx < len(self.tokens) else self.tokens[-1]

    def advance(self) -> Token:
        tok = self.peek()
        self.i += 1
        return tok

    def match_kw(self, *words: str) -> bool:
        tok = self.peek()
        if tok.kind in ("KEYWORD", "IDENT") and tok.value.upper() in words:
            self.advance()
            return True
        return False

    def expect_kw(self, word: str) -> Token:
        tok = self.peek()
        if tok.kind in ("KEYWORD", "IDENT") and tok.value.upper() == word:
            return self.advance()
        raise SQLSyntaxError(f"Expected keyword '{word}', got '{tok.value}' at position {tok.pos}")

    def expect_op(self, op: str) -> Token:
        tok = self.peek()
        if tok.kind == "OP" and tok.value == op:
            return self.advance()
        raise SQLSyntaxError(f"Expected '{op}', got '{tok.value}' at position {tok.pos}")

    def parse_ident(self) -> str:
        tok = self.peek()
        if tok.kind in ("IDENT", "KEYWORD") and tok.value.upper() not in ("FROM", "WHERE", "GROUP", "ORDER", "LIMIT", "JOIN", "INNER", "LEFT", "ON", "SET", "VALUES"):
            return self.advance().value.lower()
        raise SQLSyntaxError(f"Expected identifier, got '{tok.value}' at position {tok.pos}")

    def parse_col_ref(self) -> str:
        name = self.parse_ident()
        if self.peek().kind == "OP" and self.peek().value == ".":
            self.advance()
            return f"{name}.{self.parse_ident()}"
        return name

    def parse_literal(self) -> Any:
        tok = self.peek()
        if tok.kind == "STRING":
            self.advance()
            return tok.value[1:-1].replace("''", "'")
        if tok.kind == "NUMBER":
            self.advance()
            return float(tok.value) if "." in tok.value else int(tok.value)
        if tok.kind == "KEYWORD" and tok.value.upper() == "TRUE":
            self.advance()
            return True
        if tok.kind == "KEYWORD" and tok.value.upper() == "FALSE":
            self.advance()
            return False
        if tok.kind == "KEYWORD" and tok.value.upper() == "NULL":
            self.advance()
            return None
        raise SQLSyntaxError(f"Expected literal value, got '{tok.value}' at position {tok.pos}")

    def parse(self) -> Any:
        tok = self.peek()
        kw = tok.value.upper()
        if kw == "SELECT":
            stmt = self.parse_select()
        elif kw == "EXPLAIN":
            self.advance()
            stmt = ExplainStmt(inner=self.parse_select())
        elif kw == "CREATE":
            stmt = self.parse_create()
        elif kw == "DROP":
            stmt = self.parse_drop()
        elif kw == "INSERT":
            stmt = self.parse_insert()
        elif kw == "UPDATE":
            stmt = self.parse_update()
        elif kw == "DELETE":
            stmt = self.parse_delete()
        elif kw == "REFRESH":
            self.advance()
            self.expect_kw("MATERIALIZED")
            self.expect_kw("VIEW")
            stmt = RefreshMVStmt(name=self.parse_ident())
        elif kw == "COMPACT":
            self.advance()
            self.expect_kw("TABLE")
            stmt = CompactStmt(table=self.parse_ident())
        elif kw == "SHOW":
            stmt = self.parse_show()
        elif kw in ("DESCRIBE", "DESC"):
            self.advance()
            stmt = DescribeStmt(table=self.parse_ident())
        else:
            raise SQLSyntaxError(f"Unsupported statement starting with '{tok.value}'")

        if self.peek().kind != "EOF":
            raise SQLSyntaxError(f"Unexpected trailing token '{self.peek().value}' at position {self.peek().pos}")
        return stmt

    def parse_select(self) -> SelectStmt:
        self.expect_kw("SELECT")
        items = self.parse_select_list()
        self.expect_kw("FROM")
        table = self.parse_ident()

        table_alias = None
        if self.match_kw("AS"):
            table_alias = self.parse_ident()
        elif self.peek().kind == "IDENT" and self.peek().value.upper() not in ("VERSION", "JOIN", "INNER", "LEFT", "WHERE", "GROUP", "ORDER", "LIMIT"):
            table_alias = self.advance().value.lower()

        version_as_of = None
        if self.match_kw("VERSION"):
            self.expect_kw("AS")
            self.expect_kw("OF")
            num = self.parse_literal()
            if not isinstance(num, int):
                raise SQLSyntaxError("VERSION AS OF expects an integer snapshot ID")
            version_as_of = num

        join = None
        if self.peek().value.upper() in ("JOIN", "INNER", "LEFT"):
            jtype = "INNER"
            if self.match_kw("LEFT"):
                jtype = "LEFT"
            elif self.match_kw("INNER"):
                jtype = "INNER"
            self.expect_kw("JOIN")
            jtable = self.parse_ident()
            jalias = None
            if self.match_kw("AS"):
                jalias = self.parse_ident()
            elif self.peek().kind == "IDENT" and self.peek().value.upper() != "ON":
                jalias = self.advance().value.lower()
            self.expect_kw("ON")
            left_col = self.parse_col_ref()
            self.expect_op("=")
            right_col = self.parse_col_ref()
            join = JoinClause(jtype, jtable, jalias, left_col, right_col)

        where = self.parse_where() if self.match_kw("WHERE") else []

        group_by: list[str] = []
        if self.match_kw("GROUP"):
            self.expect_kw("BY")
            group_by.append(self.parse_col_ref())
            while self.peek().value == ",":
                self.advance()
                group_by.append(self.parse_col_ref())

        order_by: list[OrderItem] = []
        if self.match_kw("ORDER"):
            self.expect_kw("BY")
            while True:
                col = self.parse_col_ref()
                direction = "ASC"
                if self.match_kw("DESC"):
                    direction = "DESC"
                elif self.match_kw("ASC"):
                    direction = "ASC"
                order_by.append(OrderItem(col, direction))
                if self.peek().value == ",":
                    self.advance()
                else:
                    break

        limit = None
        if self.match_kw("LIMIT"):
            val = self.parse_literal()
            if not isinstance(val, int) or val < 0:
                raise SQLSyntaxError("LIMIT expects a non-negative integer")
            limit = val

        return SelectStmt(
            items=items,
            table=table,
            table_alias=table_alias,
            version_as_of=version_as_of,
            join=join,
            where=where,
            group_by=group_by,
            order_by=order_by,
            limit=limit,
        )

    def parse_select_list(self) -> list[SelectItem]:
        items = [self.parse_select_item()]
        while self.peek().value == ",":
            self.advance()
            items.append(self.parse_select_item())
        return items

    def parse_select_item(self) -> SelectItem:
        if self.peek().value == "*":
            self.advance()
            return SelectItem(raw="*", kind="star", column="*")

        tok = self.peek()
        if tok.value.upper() in AGG_FUNCS and self.peek(1).value == "(":
            func = self.advance().value.upper()
            self.expect_op("(")
            if self.peek().value == "*":
                col = self.advance().value
            else:
                col = self.parse_col_ref()
            self.expect_op(")")
            alias = self._parse_optional_alias()
            return SelectItem(raw=f"{func}({col})", kind="agg", func=func, column=col, alias=alias)

        col = self.parse_col_ref()
        alias = self._parse_optional_alias()
        return SelectItem(raw=col, kind="column", column=col, alias=alias)

    def _parse_optional_alias(self) -> str | None:
        if self.match_kw("AS"):
            return self.parse_ident()
        nxt = self.peek()
        if nxt.kind == "IDENT" and nxt.value.upper() not in ("FROM", "WHERE", "GROUP", "ORDER", "LIMIT"):
            return self.advance().value.lower()
        return None

    def parse_where(self) -> list[Predicate]:
        preds = [self.parse_predicate()]
        while self.match_kw("AND"):
            preds.append(self.parse_predicate())
        return preds

    def parse_predicate(self) -> Predicate:
        col = self.parse_col_ref()
        tok = self.peek()
        if tok.value.upper() == "IN":
            self.advance()
            self.expect_op("(")
            vals = [self.parse_literal()]
            while self.peek().value == ",":
                self.advance()
                vals.append(self.parse_literal())
            self.expect_op(")")
            return Predicate(col, "IN", vals)
        if tok.value.upper() == "LIKE":
            self.advance()
            return Predicate(col, "LIKE", self.parse_literal())
        if tok.kind == "OP" and tok.value in ("=", "!=", "<>", "<", "<=", ">", ">="):
            op = self.advance().value
            if op == "<>":
                op = "!="
            return Predicate(col, op, self.parse_literal())
        raise SQLSyntaxError(f"Unsupported predicate operator '{tok.value}' at position {tok.pos}")

    def parse_create(self) -> CreateTableStmt | CreateMVStmt:
        self.expect_kw("CREATE")
        if self.match_kw("MATERIALIZED"):
            self.expect_kw("VIEW")
            mv_name = self.parse_ident()
            self.expect_kw("AS")
            sql_start = self.peek().pos
            inner = self.parse_select()
            return CreateMVStmt(name=mv_name, query=inner, query_sql=self.raw_sql[sql_start:].strip())

        self.expect_kw("TABLE")
        if_not_exists = False
        if self.match_kw("IF"):
            self.expect_kw("NOT")
            self.expect_kw("EXISTS")
            if_not_exists = True
        table = self.parse_ident()
        self.expect_op("(")
        columns: list[tuple[str, str]] = []
        while True:
            col_name = self.parse_ident()
            col_type = self.parse_ident().upper()
            columns.append((col_name, col_type))
            if self.peek().value == ",":
                self.advance()
            else:
                break
        self.expect_op(")")

        pk = None
        part = None
        while self.peek().kind != "EOF":
            if self.match_kw("PRIMARY"):
                self.expect_kw("KEY")
                self.expect_op("(")
                pk = self.parse_ident()
                self.expect_op(")")
            elif self.match_kw("PARTITION"):
                self.expect_kw("BY")
                self.expect_op("(")
                part = self.parse_ident()
                self.expect_op(")")
            else:
                break
        return CreateTableStmt(table=table, columns=columns, primary_key=pk, partition_by=part, if_not_exists=if_not_exists)

    def parse_drop(self) -> DropTableStmt | DropMVStmt:
        self.expect_kw("DROP")
        if self.match_kw("MATERIALIZED"):
            self.expect_kw("VIEW")
            if_exists = False
            if self.match_kw("IF"):
                self.expect_kw("EXISTS")
                if_exists = True
            return DropMVStmt(name=self.parse_ident(), if_exists=if_exists)
        self.expect_kw("TABLE")
        if_exists = False
        if self.match_kw("IF"):
            self.expect_kw("EXISTS")
            if_exists = True
        return DropTableStmt(table=self.parse_ident(), if_exists=if_exists)

    def parse_insert(self) -> InsertStmt:
        self.expect_kw("INSERT")
        self.expect_kw("INTO")
        table = self.parse_ident()
        columns = None
        if self.peek().value == "(":
            self.advance()
            columns = [self.parse_ident()]
            while self.peek().value == ",":
                self.advance()
                columns.append(self.parse_ident())
            self.expect_op(")")
        self.expect_kw("VALUES")
        rows: list[list[Any]] = []
        while True:
            self.expect_op("(")
            vals = [self.parse_literal()]
            while self.peek().value == ",":
                self.advance()
                vals.append(self.parse_literal())
            self.expect_op(")")
            rows.append(vals)
            if self.peek().value == ",":
                self.advance()
            else:
                break
        return InsertStmt(table=table, columns=columns, rows=rows)

    def parse_update(self) -> UpdateStmt:
        self.expect_kw("UPDATE")
        table = self.parse_ident()
        self.expect_kw("SET")
        assignments: dict[str, Any] = {}
        while True:
            col = self.parse_ident()
            self.expect_op("=")
            assignments[col] = self.parse_literal()
            if self.peek().value == ",":
                self.advance()
            else:
                break
        where = self.parse_where() if self.match_kw("WHERE") else []
        return UpdateStmt(table=table, assignments=assignments, where=where)

    def parse_delete(self) -> DeleteStmt:
        self.expect_kw("DELETE")
        self.expect_kw("FROM")
        table = self.parse_ident()
        where = self.parse_where() if self.match_kw("WHERE") else []
        return DeleteStmt(table=table, where=where)

    def parse_show(self) -> ShowStmt:
        self.expect_kw("SHOW")
        if self.match_kw("TABLES"):
            return ShowStmt("TABLES")
        if self.match_kw("MATERIALIZED"):
            self.expect_kw("VIEWS")
            return ShowStmt("MATERIALIZED_VIEWS")
        if self.match_kw("SNAPSHOTS"):
            self.expect_kw("FROM")
            return ShowStmt("SNAPSHOTS", table=self.parse_ident())
        if self.match_kw("SEGMENTS"):
            self.expect_kw("FROM")
            return ShowStmt("SEGMENTS", table=self.parse_ident())
        raise SQLSyntaxError(f"Unsupported SHOW target '{self.peek().value}'")


def parse_sql(sql: str) -> Any:
    return SQLParser(sql).parse()
