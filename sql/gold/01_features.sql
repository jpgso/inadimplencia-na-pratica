-- Uma linha por cliente, com as variáveis do modelo. Só entram meses anteriores ao do alvo
-- (outubro de 2005). O mesmo cálculo existe em `cards.window_features`, usado para um cliente só no
-- simulador; um teste confere que os dois dão o mesmo resultado.
CREATE OR REPLACE TABLE gold.features AS
WITH shares AS (
    SELECT
        m.client_id,
        m.months_ago,
        m.status::DOUBLE AS status,
        m.bill / c.credit_limit AS usage,  -- negativo quando o cliente tem crédito a favor
        m.paid / c.credit_limit AS paid_share
    FROM silver.months AS m
    JOIN silver.clients AS c USING (client_id)
    WHERE m.reference_month < DATE '2005-10-01'
),
history AS (
    SELECT
        client_id,
        max(status) FILTER (months_ago = 0) AS status_0,
        max(usage) FILTER (months_ago = 0) AS usage_0,
        max(paid_share) FILTER (months_ago = 0) AS paid_share_0,
        max(status) FILTER (months_ago = 1) AS status_1,
        max(usage) FILTER (months_ago = 1) AS usage_1,
        max(paid_share) FILTER (months_ago = 1) AS paid_share_1,
        max(status) FILTER (months_ago = 2) AS status_2,
        max(usage) FILTER (months_ago = 2) AS usage_2,
        max(paid_share) FILTER (months_ago = 2) AS paid_share_2,
        max(status) FILTER (months_ago = 3) AS status_3,
        max(usage) FILTER (months_ago = 3) AS usage_3,
        max(paid_share) FILTER (months_ago = 3) AS paid_share_3,
        max(status) FILTER (months_ago = 4) AS status_4,
        max(usage) FILTER (months_ago = 4) AS usage_4,
        max(paid_share) FILTER (months_ago = 4) AS paid_share_4,
        max(status) FILTER (months_ago = 5) AS status_5,
        max(usage) FILTER (months_ago = 5) AS usage_5,
        max(paid_share) FILTER (months_ago = 5) AS paid_share_5,
        count(*) FILTER (status > 0)::DOUBLE AS late_months,
        max(status) AS worst_status,
        avg(usage) AS usage_mean,
        arg_min(usage, months_ago) - arg_max(usage, months_ago) AS usage_change,
        avg(greatest(usage, 0)) AS owed,
        avg(paid_share) AS paid
    FROM shares
    GROUP BY client_id
)
SELECT
    c.client_id,
    c.target,
    c.credit_limit,
    c.sex,
    c.education,
    c.marriage,
    c.age::DOUBLE AS age,
    h.* EXCLUDE (client_id, owed, paid),
    -- parte da dívida média paga por mês; quem não deve nada fica em 1 (paga tudo)
    CASE WHEN h.owed > 0 THEN least(h.paid / h.owed, 1.0) ELSE 1.0 END AS paid_to_owed
FROM silver.clients AS c
JOIN history AS h USING (client_id)
ORDER BY c.client_id;
