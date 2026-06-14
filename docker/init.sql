-- PPIS PostgreSQL Schema Initialisation
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

CREATE TABLE IF NOT EXISTS district_metrics (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    district VARCHAR(100) NOT NULL,
    state VARCHAR(100),
    timestamp TIMESTAMPTZ DEFAULT NOW(),
    inflation_index FLOAT,
    unemployment_rate FLOAT,
    risk_level VARCHAR(20),
    risk_score FLOAT,
    anomaly_count INT DEFAULT 0
);

CREATE TABLE IF NOT EXISTS decision_log (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    decision_id VARCHAR(100) UNIQUE NOT NULL,
    district_id VARCHAR(100),
    risk_level VARCHAR(20),
    action TEXT,
    autonomy_level INT DEFAULT 1,
    confidence FLOAT,
    human_reviewed BOOLEAN DEFAULT FALSE,
    timestamp TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS security_incidents (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    incident_id VARCHAR(100) UNIQUE NOT NULL,
    source VARCHAR(100),
    threat_level VARCHAR(20),
    blocked BOOLEAN DEFAULT FALSE,
    signals_fired TEXT[],
    timestamp TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS intelligence_graph_snapshots (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    snapshot_type VARCHAR(50),
    n_entities INT,
    n_relations INT,
    data JSONB,
    timestamp TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_district_metrics_district ON district_metrics(district);
CREATE INDEX IF NOT EXISTS idx_district_metrics_timestamp ON district_metrics(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_decision_log_timestamp ON decision_log(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_security_incidents_timestamp ON security_incidents(timestamp DESC);

COMMENT ON TABLE district_metrics IS 'Real-time district risk metrics from PPIS ML pipeline';
COMMENT ON TABLE decision_log IS 'Immutable audit trail of all AI-driven governance decisions';
COMMENT ON TABLE security_incidents IS 'Data poisoning and security threat log';
