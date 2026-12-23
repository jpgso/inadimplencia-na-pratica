-- Um cliente por mês: a tabela larga da origem (6 colunas por medida) vira longa.
-- months_ago = 0 é setembro de 2005, o último mês antes do alvo; 5 é abril.
CREATE OR REPLACE TABLE silver.months AS
WITH long AS (
    SELECT "ID" AS client_id, 0 AS months_ago, "PAY_0" AS status, "BILL_AMT1" AS bill, "PAY_AMT1" AS paid FROM bronze.uci
    UNION ALL SELECT "ID", 1, "PAY_2", "BILL_AMT2", "PAY_AMT2" FROM bronze.uci
    UNION ALL SELECT "ID", 2, "PAY_3", "BILL_AMT3", "PAY_AMT3" FROM bronze.uci
    UNION ALL SELECT "ID", 3, "PAY_4", "BILL_AMT4", "PAY_AMT4" FROM bronze.uci
    UNION ALL SELECT "ID", 4, "PAY_5", "BILL_AMT5", "PAY_AMT5" FROM bronze.uci
    UNION ALL SELECT "ID", 5, "PAY_6", "BILL_AMT6", "PAY_AMT6" FROM bronze.uci
)
SELECT
    long.client_id::INTEGER AS client_id,
    long.months_ago::INTEGER AS months_ago,
    (DATE '2005-09-01' - to_months(long.months_ago::INTEGER))::DATE AS reference_month,
    long.status::INTEGER AS status,  -- -2 sem uso, -1 pago integral, 0 crédito rotativo, 1 a 8 meses de atraso
    long.bill::DOUBLE AS bill,
    long.paid::DOUBLE AS paid
FROM long
SEMI JOIN silver.clients USING (client_id);
