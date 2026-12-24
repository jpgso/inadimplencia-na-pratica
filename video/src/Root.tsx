import { Composition } from 'remotion';
import { Fila } from './Fila';

export const RemotionRoot = () => (
  <Composition id="Fila" component={Fila} width={1080} height={1080} fps={30} durationInFrames={600} />
);
