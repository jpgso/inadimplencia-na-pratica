import { loadFont } from '@remotion/fonts';
import type { ReactNode } from 'react';
import { AbsoluteFill, Easing, Interactive, Sequence, interpolate, staticFile, useCurrentFrame, useVideoConfig } from 'remotion';
import decision from '../../reports/decisao.json';
import model from '../../reports/modelo_final.json';
import { CUES, Multidao } from './Multidao';

loadFont({ family: 'Letreiro', url: staticFile('letreiro.woff2') });
loadFont({ family: 'Formulario', url: staticFile('formulario.woff2'), weight: '400 800' });

// Os números vêm dos relatórios, como na página.
const percent = (value: number) => `${Math.round(100 * value)}%`;
const { orders } = decision;
const clients = model.clients.toLocaleString('pt-BR');

/** Um bloco de texto que entra subindo e sai parado. */
const Text = ({ children }: { readonly children: ReactNode }) => {
  const frame = useCurrentFrame();
  const { durationInFrames } = useVideoConfig();
  return (
    <Interactive.Div
      name="Texto"
      style={{
        position: 'absolute',
        top: 100,
        left: 80,
        width: 920,
        opacity: interpolate(frame, [0, 10, durationInFrames - 8, durationInFrames], [0, 1, 1, 0], {
          extrapolateLeft: 'clamp',
          extrapolateRight: 'clamp',
        }),
        translate: interpolate(frame, [0, 16], ['0px 24px', '0px 0px'], {
          extrapolateLeft: 'clamp',
          extrapolateRight: 'clamp',
          easing: Easing.bezier(0.16, 1, 0.3, 1),
        }),
      }}
    >
      {children}
    </Interactive.Div>
  );
};

const Big = ({ children, color = '#14163a' }: { readonly children: ReactNode; readonly color?: string }) => (
  <div style={{ fontFamily: 'Letreiro', fontSize: 84, lineHeight: 1.36, textWrap: 'balance', color }}>{children}</div>
);

const Small = ({ children }: { readonly children: ReactNode }) => (
  <div style={{ marginTop: 18, fontFamily: 'Formulario', fontSize: 46, lineHeight: 1.3 }}>{children}</div>
);

const Cut = () => {
  const frame = useCurrentFrame();
  return (
    <Interactive.Div
      name="Corte dos 20%"
      style={{
        position: 'absolute',
        left: 214,
        bottom: 100,
        width: 5,
        height: 490,
        backgroundColor: '#14163a',
        transformOrigin: '50% 100%',
        scale: interpolate(frame, [0, 18], ['1 0', '1 1'], {
          extrapolateLeft: 'clamp',
          extrapolateRight: 'clamp',
          easing: Easing.bezier(0.16, 1, 0.3, 1),
        }),
      }}
    />
  );
};

/** Dinheiro alcançado pelos primeiros 20% de cada fila. */
const Bar = ({ label, value, at, model }: { readonly label: string; readonly value: number; readonly at: number; readonly model: boolean }) => {
  const frame = useCurrentFrame();
  const width = interpolate(frame, [at, at + 22], [0, 100 * value], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: Easing.bezier(0.16, 1, 0.3, 1),
  });
  return (
    <div style={{ marginBottom: 26, fontFamily: 'Formulario', fontSize: 40 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between' }}>
        <span>{label}</span>
        <b style={{ fontWeight: 800 }}>{percent(value)}</b>
      </div>
      <div style={{ marginTop: 6, height: 54, backgroundColor: '#f1f3fc' }}>
        <div style={{ width: `${width}%`, height: '100%', backgroundColor: model ? '#9b9ebd' : '#14163a' }} />
      </div>
    </div>
  );
};

const Comparison = () => (
  <AbsoluteFill style={{ top: 500, height: 580, padding: '50px 80px', backgroundColor: '#ffffff' }}>
    <Bar label="Só a chance do modelo" value={orders.chance.money} at={6} model />
    <Bar label="Tabela de atraso × fatura" value={orders.rule_expected.money} at={14} model={false} />
    <Bar label="Chance do modelo × fatura" value={orders.expected.money} at={22} model />
  </AbsoluteFill>
);

export const Fila = () => (
  <AbsoluteFill style={{ backgroundColor: '#ffffff', color: '#14163a' }}>
    <AbsoluteFill style={{ top: 530, height: 450 }}>
      <Multidao />
    </AbsoluteFill>
    <Sequence name="Corte" from={CUES.alert} layout="none">
      <Cut />
    </Sequence>
    <Sequence name="A carteira" durationInFrames={62}>
      <Text>
        <Big>Cada ponto é um cliente</Big>
        <Small>São {clients}, de um banco de Taiwan, em 2005.</Small>
      </Text>
    </Sequence>
    <Sequence name="Quem não pagou" from={62} durationInFrames={83}>
      <Text>
        <Big color="#c8161d">{Math.round(100 * model.default_rate)} em cada 100 não pagaram</Big>
        <Small>O banco só descobre um mês depois.</Small>
      </Text>
    </Sequence>
    <Sequence name="O modelo" from={145} durationInFrames={180}>
      <Text>
        <Big>O modelo forma a fila</Big>
        <Small>
          Os primeiros 20% reúnem <b style={{ color: '#c8161d' }}>{percent(orders.chance.recall)} de quem não pagou</b>.
        </Small>
      </Text>
    </Sequence>
    <Sequence name="O dinheiro" from={325} durationInFrames={65}>
      <Text>
        <Big>E o dinheiro?</Big>
        <Small>A mesma fila alcança {percent(orders.chance.money)} do valor que ficou sem pagar.</Small>
      </Text>
    </Sequence>
    <Sequence name="A fatura" from={390} durationInFrames={95}>
      <Text>
        <Big>Chance × fatura: {percent(orders.expected.money)}</Big>
        <Small>Contar o tamanho da dívida muda quem vem primeiro.</Small>
      </Text>
    </Sequence>
    <Sequence name="Comparação" from={485} layout="none">
      <Comparison />
    </Sequence>
    <Sequence name="Sem modelo" from={485} durationInFrames={115}>
      <Text>
        <Big>Sem modelo nenhum: {percent(orders.rule_expected.money)}</Big>
        <Small>É o dinheiro que os primeiros 20% alcançam. A fatura pesou mais que o modelo.</Small>
      </Text>
    </Sequence>
  </AbsoluteFill>
);
