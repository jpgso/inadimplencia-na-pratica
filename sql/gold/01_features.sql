-- As variáveis dos modelos, calculadas em uma janela de `n` meses que termina `first` meses antes
-- de outubro de 2005 (first = 0 é setembro). O sufixo conta os meses para trás dentro da janela.
CREATE OR REPLACE MACRO window_features(first, n) AS TABLE
WITH monthly AS (
    SELECT
        m.client_id,
        m.months_ago - first AS lag,
        m.status::DOUBLE AS status,
        m.bill / c.credit_limit AS usage,  -- negativo quando o cliente tem crédito a favor
        m.paid / c.credit_limit AS paid_share
    FROM silver.months AS m
    JOIN silver.clients AS c USING (client_id)
    WHERE m.months_ago BETWEEN first AND first + n - 1
),
summary AS (
    SELECT
        client_id,
        max(status) FILTER (lag = 0) AS status_0,
        max(usage) FILTER (lag = 0) AS usage_0,
        max(paid_share) FILTER (lag = 0) AS paid_share_0,
        max(status) FILTER (lag = 1) AS status_1,
        max(usage) FILTER (lag = 1) AS usage_1,
        max(paid_share) FILTER (lag = 1) AS paid_share_1,
        max(status) FILTER (lag = 2) AS status_2,
        max(usage) FILTER (lag = 2) AS usage_2,
        max(paid_share) FILTER (lag = 2) AS paid_share_2,
        max(status) FILTER (lag = 3) AS status_3,
        max(usage) FILTER (lag = 3) AS usage_3,
        max(paid_share) FILTER (lag = 3) AS paid_share_3,
        max(status) FILTER (lag = 4) AS status_4,
        max(usage) FILTER (lag = 4) AS usage_4,
        max(paid_share) FILTER (lag = 4) AS paid_share_4,
        max(status) FILTER (lag = 5) AS status_5,
        max(usage) FILTER (lag = 5) AS usage_5,
        max(paid_share) FILTER (lag = 5) AS paid_share_5,
        count(*) FILTER (status > 0)::DOUBLE AS late_months,
        max(status) AS worst_status,
        avg(usage) AS usage_mean,
        arg_min(usage, lag) - arg_max(usage, lag) AS usage_change,
        avg(greatest(usage, 0)) AS owed,
        avg(paid_share) AS paid
    FROM monthly
    GROUP BY client_id
)
SELECT
    client_id,
    summary.* EXCLUDE (client_id, owed, paid),
    -- parte da dívida média paga por mês; quem não deve nada fica em 1 (paga tudo)
    CASE WHEN owed > 0 THEN least(paid / owed, 1.0) ELSE 1.0 END AS paid_to_owed
FROM summary;

-- Quem não paga em outubro: os seis meses, de abril a setembro.
CREATE OR REPLACE TABLE gold.default_risk AS
SELECT c.client_id, c.target, c.credit_limit, c.sex, c.education, c.marriage, c.age::DOUBLE AS age,
    w.* EXCLUDE (client_id)
FROM silver.clients AS c
JOIN window_features(0, 6) AS w USING (client_id)
ORDER BY c.client_id;

-- Quem estará usando 80% ou mais do limite três meses depois: aprende com abril a junho.
CREATE OR REPLACE TABLE gold.debt_training AS
SELECT c.client_id, (september.bill / c.credit_limit >= 0.8)::INTEGER AS target, c.credit_limit,
    w.* EXCLUDE (client_id)
FROM silver.clients AS c
JOIN window_features(3, 3) AS w USING (client_id)
JOIN silver.months AS september ON september.client_id = c.client_id AND september.months_ago = 0
ORDER BY c.client_id;

-- As mesmas colunas com julho a setembro: a previsão olha três meses para a frente, sem alvo.
CREATE OR REPLACE TABLE gold.debt_today AS
SELECT c.client_id, c.credit_limit, w.* EXCLUDE (client_id)
FROM silver.clients AS c
JOIN window_features(0, 3) AS w USING (client_id)
ORDER BY c.client_id;
