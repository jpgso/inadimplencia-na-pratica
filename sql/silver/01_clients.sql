-- Um cliente por linha, com os códigos traduzidos. Clientes idênticos em tudo menos no número
-- saem aqui: repetidos, eles poderiam cair no treino e na validação ao mesmo tempo.
CREATE OR REPLACE TABLE silver.clients AS
SELECT
    "ID"::INTEGER AS client_id,
    "LIMIT_BAL"::DOUBLE AS credit_limit,
    CASE "SEX" WHEN 1 THEN 'M' WHEN 2 THEN 'F' END AS sex,
    CASE "EDUCATION"
        WHEN 1 THEN 'pos_graduacao'
        WHEN 2 THEN 'graduacao'
        WHEN 3 THEN 'ensino_medio'
        ELSE 'outros'  -- 4 é "outros"; 0, 5 e 6 não têm significado na documentação
    END AS education,
    CASE "MARRIAGE" WHEN 1 THEN 'casado' WHEN 2 THEN 'solteiro' ELSE 'outros' END AS marriage,
    "AGE"::INTEGER AS age,
    "default payment next month"::INTEGER AS target
FROM (
    SELECT min("ID") AS "ID", * EXCLUDE ("ID") FROM bronze.uci GROUP BY ALL
);
