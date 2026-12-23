// Números no formato brasileiro.

const formatter = (options) => {
  const intl = new Intl.NumberFormat('pt-BR', options);
  return (value) => intl.format(value).replace('-', '−');
};

export const int = formatter({ maximumFractionDigits: 0 });
export const percent = formatter({ style: 'percent', maximumFractionDigits: 0 });
export const decimal = (digits) =>
  formatter({ minimumFractionDigits: digits, maximumFractionDigits: digits });
const short = formatter({ maximumFractionDigits: 1 });
export const money = (value) => `NT$ ${int(value)}`;
export const millions = (value, digits = 0) => `NT$ ${decimal(digits)(value / 1e6)} mi`;
/** Em milhares, para caber em uma coluna estreita: 139, 4,9 e 0. */
export const thousands = (value) => (value < 10000 ? short : int)(value / 1000);
