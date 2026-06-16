"""Source-specific ingestion adapters.

Each adapter's job: read one vendor format and emit a *standardized* trade/event
DataFrame. Downstream layers depend only on the standardized schema, never on the
vendor format. Add an XBID adapter here later without changing features/ or
visualization/.
"""
