# Tetris con Deep Q-Learning

Agente de aprendizaje por refuerzo que aprende a jugar **Tetris** mediante
**Deep Q-Learning (DQN)**, implementado con **TF-Agents**.

## Entorno

- **Juego:** ALE/Tetris-v5 (Atari Learning Environment).
- **Wrappers:** `FrameStack4` + `AtariPreprocessing` (preprocesado Atari estándar).
- **Observación:** 4 frames apilados de 84 × 84 en escala de grises (shape `(84, 84, 4)`).
- **Espacio de acciones (5):** NOOP, FIRE, RIGHT, LEFT, DOWN.
- **Seed:** 42 (reproducibilidad).

## Arquitectura

- **Red:** Q-Network (Deep Q-Network) para aproximar la función de valor Q.
- **Agente:** `DqnAgent` de TF-Agents.
- **Optimizador:** RMSProp (learning rate 2.5e-4, decay 0.95).
- **Epsilon:** decay polinomial (exploración → explotación).
- **Replay buffer:** capacidad de 20000 trayectorias.
- **Update period:** cada 4 pasos.

## Entrenamiento

- **Iteraciones:** 100 000 (el notebook indica que el ideal para convergencia total
  es ~1 000 000).
- **Driver de recolección:** `DynamicStepDriver`.
- **Métricas:** pérdida del DQN por iteración + métricas de TF-Agents.

## Resultados

| Métrica | Valor |
|---|---|
| Pérdida al final del entrenamiento | **0.00000** |
| Iteraciones ejecutadas | 100 000 (loss convergida desde ~99 999) |
| Episodios evaluados | 1 000 |
| Replay buffer | 20 000 / 20 000 lleno |

Se genera una **animación GIF** del agente jugando Tetris (via `matplotlib.animation`)
para visualizar el comportamiento aprendido.

## Cómo usar

1. Instalar dependencias: `gym[all]`, `tf-agents`, `tensorflow`, `numpy`, `matplotlib`.
2. Abrir `tetris_dqn_tf_agents.ipynb` en Google Colab.
3. Ejecutar todas las celdas en orden: entorno → red → agente → buffer → entrenamiento →
   visualización.

## Dependencias

- Python 3.x
- TensorFlow 2.15+
- TF-Agents
- Gym / Atari (ALE)
- NumPy, Matplotlib

## Referencias

- [How I trained a neural network to play Tetris using Reinforcement Learning — Tim Hanewich](https://timhanewich.medium.com/how-i-trained-a-neural-network-to-play-tetris-using-reinforcement-learning-ecfa529c767a)

## Autores

- Diego Alejandro Arboleda Cuero
- Nicolas Mendoza