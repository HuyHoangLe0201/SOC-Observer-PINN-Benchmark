"""
Academic Conceptual Schematics for eTransportation (Elsevier) Fig. 2 & Fig. 3:
  - Fig. 2: (a) Coupled electro-thermal-aging dynamics, (b) Augmented equivalent-
    circuit model, (c) OCV slope & LFP observability.
  - Fig. 3: Exogenously decoupled PIDKF closed-loop observer architecture.
Polished with subtle card shadows, soft vertical gradients, colored accent bars,
double-ringed summing nodes, and highlighted observability zone.
Outputs strictly to submission_etransportation/fig{2,3}.{pdf,png}.
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_conceptual_figures import build_pgfplots_data, compile_vector_and_png


def get_etran_mechanism_tex(data):
    """Return polished academic LaTeX + PGFPlots source for Fig. 2 (17.0 cm true width)."""
    lfp_band_poly = data["lfp_env_hi"] + " " + data["lfp_env_lo"]
    return r"""\documentclass[10pt]{article}
\usepackage[paperwidth=17.6cm,paperheight=6.7cm,margin=0.3cm]{geometry}
\pagestyle{empty}
\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb}
\usepackage{mathptmx}
\usepackage{xcolor}
\usepackage{tikz}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usetikzlibrary{arrows.meta,calc}

\pgfdeclarelayer{bg}
\pgfsetlayers{bg,main}

% Restrained academic palette
\definecolor{ink}{RGB}{35,35,35}
\definecolor{midgray}{RGB}{120,125,130}
\definecolor{lightbg}{RGB}{246,247,249}
\definecolor{okblue}{RGB}{0,98,155}
\definecolor{okver}{RGB}{185,65,20}
\definecolor{okgreen}{RGB}{0,130,95}

\begin{document}\noindent
\begin{tikzpicture}[
    x=1cm, y=1cm,
    >=Stealth,
    text=ink,
    font=\fontsize{7.8}{9.2}\selectfont,
    arr/.style={-{Stealth[length=1.45mm]}, line width=0.7pt, draw=ink},
]

% Clean vertical panel dividers
\draw[midgray!40, line width=0.5pt] (5.55, 0.30) -- (5.55, 5.35);
\draw[midgray!40, line width=0.5pt] (11.45, 0.30) -- (11.45, 5.35);

% =========================================================================
% PANEL (a): Coupled electro-thermal-aging dynamics (x = 0.00 .. 5.40)
% =========================================================================
\node[anchor=south west, font=\fontsize{8.0}{9.4}\selectfont] at (0.00, 5.45)
    {\textbf{(a)} Electro-thermal-aging coupling};

\node[draw=okver!80, line width=0.6pt, rounded corners=1.2pt,
      top color=okver!10, bottom color=white,
      path picture={\fill[okver!85] (path picture bounding box.north west) rectangle ([yshift=-0.07cm]path picture bounding box.north east);},
      text width=3.15cm, minimum height=0.84cm, align=center] (nth) at (2.70, 4.45)
    {\hyphenpenalty=10000\exhyphenpenalty=10000\textbf{Thermal Dynamics ($T_k$)}\\[1.5pt]{\fontsize{6.6}{7.6}\selectfont Joule heating vs.\ convection}};

\node[draw=ink!80, line width=0.6pt, rounded corners=1.2pt,
      top color=midgray!12, bottom color=white,
      path picture={\fill[ink!75] (path picture bounding box.north west) rectangle ([yshift=-0.07cm]path picture bounding box.north east);},
      text width=2.04cm, minimum height=0.90cm, align=center] (nag) at (1.10, 1.42)
    {\hyphenpenalty=10000\exhyphenpenalty=10000\textbf{Degradation ($\text{SOH}$)}\\[1.5pt]{\fontsize{6.6}{7.6}\selectfont SEI growth \&\\active Li loss}};

\node[draw=okblue, line width=0.6pt, rounded corners=1.2pt,
      top color=okblue!10, bottom color=white,
      path picture={\fill[okblue!85] (path picture bounding box.north west) rectangle ([yshift=-0.07cm]path picture bounding box.north east);},
      text width=2.14cm, minimum height=0.90cm, align=center] (nel) at (4.26, 1.42)
    {\hyphenpenalty=10000\exhyphenpenalty=10000\textbf{Cell Parameters}\\[1.5pt]{\fontsize{6.6}{7.6}\selectfont Impedance $R_{0,k}$ \&\\capacity $Q_{\text{eff},k}$}};

\begin{pgfonlayer}{bg}
    \foreach \nd in {nth, nag, nel} {
        \fill[ink!8, rounded corners=1.2pt]
            ([xshift=0.04cm,yshift=-0.04cm]\nd.south west) rectangle ([xshift=0.04cm,yshift=-0.04cm]\nd.north east);
    }
\end{pgfonlayer}

% Subtle central coupling hub focal badge
\node[draw=midgray!55, line width=0.5pt, circle, fill=lightbg!95,
      minimum size=0.80cm, inner sep=0pt, align=center, font=\fontsize{5.6}{6.4}\selectfont, text=ink!75]
    (chub) at (2.70, 2.90) {Coupled\\loop};
\draw[midgray!45, densely dashed, line width=0.4pt] (2.70, 2.90) circle (0.46cm);

% Directional coupling arrows bowing gently inward (strictly clear of divider x = 5.55)
\draw[arr, draw=okver] (3.60, 4.03) to[out=-105, in=120] (nel.north);
\node[anchor=south west, align=left, font=\fontsize{6.3}{7.3}\selectfont, text=okver] at (3.94, 2.74)
    {Arrhenius surge\\($R_{0,k}\uparrow$ at low $T$)};

\draw[arr, draw=ink!75] (nag.north) to[out=60, in=-75] (1.80, 4.03);
\node[anchor=south east, align=right, font=\fontsize{6.3}{7.3}\selectfont, text=ink!85] at (1.44, 2.74)
    {Thermal--kinetic\\aging stress};

\draw[arr, draw=okver] (nag.east) -- (nel.west);
\node[anchor=north, align=center, font=\fontsize{6.5}{7.5}\selectfont, text=okver] at (2.70, 0.78)
    {Irreversible drift ($R_{0,k}\uparrow,\; Q_{\text{eff},k}\downarrow$)};

% =========================================================================
% PANEL (b): Augmented equivalent-circuit model (x = 5.75 .. 11.25)
% =========================================================================
\node[anchor=south west, font=\fontsize{8.0}{9.4}\selectfont] at (5.75, 5.45)
    {\textbf{(b)} Augmented equivalent-circuit model};

% Soft background plate behind upper ECM circuit
\shade[top color=lightbg!85, bottom color=white, draw=midgray!35, line width=0.45pt, rounded corners=2pt]
    (5.76, 2.66) rectangle (11.28, 5.14);

% OCV source & circuit rails (y = 2.98 .. 4.38)
\draw[ink, line width=0.6pt] (6.12, 2.98) -- (6.12, 3.32);
\draw[ink, line width=0.6pt, fill=white] (6.12, 3.68) circle (0.36);
\node[align=center, font=\fontsize{6.1}{7.0}\selectfont] at (6.12, 3.68) {OCV\\[-1pt]($z_k$)};
\draw[ink, line width=0.6pt] (6.12, 4.04) -- (6.12, 4.38) -- (6.52, 4.38);
\draw[-{Stealth[length=1.2mm]}, line width=0.55pt, draw=ink] (6.18, 4.54) -- (6.46, 4.54);
\node[font=\fontsize{6.8}{7.6}\selectfont] at (6.32, 4.70) {$I_k$};

% Series resistor R_{0,k} (blue, adaptive)
\draw[okblue, line width=0.8pt]
    (6.52, 4.38) -- (6.60, 4.52) -- (6.70, 4.24) -- (6.80, 4.52) -- (6.90, 4.24) -- (7.00, 4.52) -- (7.08, 4.38);
\draw[-{Stealth[length=1.1mm]}, line width=0.55pt, draw=okblue] (6.60, 4.16) -- (7.00, 4.62);
\node[font=\fontsize{7.2}{8.0}\selectfont, text=okblue] at (6.80, 4.82) {$R_{0,k}$};

% RC Pair 1
\draw[ink, line width=0.6pt] (7.08, 4.38) -- (7.30, 4.38);
\draw[ink!75, line width=0.55pt] (7.30, 4.38) -- (7.30, 4.64) -- (7.40, 4.64);
\draw[ink!75, line width=0.55pt] (7.40, 4.64) -- (7.46, 4.76) -- (7.54, 4.52) -- (7.62, 4.76) -- (7.70, 4.52) -- (7.76, 4.64) -- (7.90, 4.64) -- (7.90, 4.38);
\draw[ink!75, line width=0.55pt] (7.30, 4.38) -- (7.30, 4.10) -- (7.54, 4.10);
\draw[ink!75, line width=0.85pt] (7.54, 4.24) -- (7.54, 3.96);
\draw[ink!75, line width=0.85pt] (7.66, 4.24) -- (7.66, 3.96);
\draw[ink!75, line width=0.55pt] (7.66, 4.10) -- (7.90, 4.10) -- (7.90, 4.38);
\node[font=\fontsize{6.6}{7.4}\selectfont, text=ink!80] at (7.60, 4.94) {$R_1, C_1$};
\node[font=\fontsize{6.8}{7.6}\selectfont, text=ink!80] at (7.60, 3.68) {$U_{1,k}$};

% Wire + RC Pair 2
\draw[ink, line width=0.6pt] (7.90, 4.38) -- (8.12, 4.38);
\draw[ink!75, line width=0.55pt] (8.12, 4.38) -- (8.12, 4.64) -- (8.22, 4.64);
\draw[ink!75, line width=0.55pt] (8.22, 4.64) -- (8.28, 4.76) -- (8.36, 4.52) -- (8.44, 4.76) -- (8.52, 4.52) -- (8.58, 4.64) -- (8.72, 4.64) -- (8.72, 4.38);
\draw[ink!75, line width=0.55pt] (8.12, 4.38) -- (8.12, 4.10) -- (8.36, 4.10);
\draw[ink!75, line width=0.85pt] (8.36, 4.24) -- (8.36, 3.96);
\draw[ink!75, line width=0.85pt] (8.48, 4.24) -- (8.48, 3.96);
\draw[ink!75, line width=0.55pt] (8.48, 4.10) -- (8.72, 4.10) -- (8.72, 4.38);
\node[font=\fontsize{6.6}{7.4}\selectfont, text=ink!80] at (8.42, 4.94) {$R_2, C_2$};
\node[font=\fontsize{6.8}{7.6}\selectfont, text=ink!80] at (8.42, 3.68) {$U_{2,k}$};

% Hysteresis element V_{h,k} with soft shadow & gradient
\draw[ink, line width=0.6pt] (8.72, 4.38) -- (8.94, 4.38);
\fill[ink!8, rounded corners=0.8pt] (8.97, 4.11) rectangle (9.51, 4.59);
\draw[okblue, line width=0.6pt, rounded corners=0.8pt, top color=okblue!16, bottom color=okblue!3]
    (8.94, 4.14) rectangle (9.48, 4.62);
\node[font=\fontsize{7.2}{8.0}\selectfont, text=okblue] at (9.21, 4.38) {$V_{h,k}$};

% Passivity-projected residual block with soft shadow & gradient
\draw[ink, line width=0.6pt] (9.48, 4.38) -- (9.70, 4.38);
\fill[ink!8, rounded corners=0.8pt] (9.73, 4.07) rectangle (10.55, 4.63);
\draw[okgreen, dashed, line width=0.65pt, rounded corners=0.8pt, top color=okgreen!16, bottom color=okgreen!3]
    (9.70, 4.10) rectangle (10.52, 4.66);
\node[font=\fontsize{7.0}{8.0}\selectfont, text=okgreen!85!black] at (10.11, 4.38) {$\delta\hat{V}_k$};

% Output terminals + / - / V_{t,k}
\draw[ink, line width=0.6pt] (10.52, 4.38) -- (10.90, 4.38);
\draw[ink, line width=0.6pt] (6.12, 2.98) -- (10.90, 2.98);
\draw[ink, line width=0.6pt, fill=white] (10.90, 4.38) circle (1.5pt);
\draw[ink, line width=0.6pt, fill=white] (10.90, 2.98) circle (1.5pt);
\node[font=\fontsize{6.6}{7.2}\selectfont] at (10.90, 4.60) {$+$};
\node[font=\fontsize{6.6}{7.2}\selectfont] at (10.90, 2.77) {$-$};
\node[font=\fontsize{7.6}{8.6}\selectfont] at (11.12, 3.68) {$V_{t,k}$};

% Tinted Booktabs-style academic specification table (y = 0.58 .. 2.38)
\fill[okblue!5]  (5.78, 1.78) rectangle (11.24, 2.38);
\fill[lightbg]   (5.78, 1.18) rectangle (11.24, 1.78);
\fill[okgreen!6] (5.78, 0.58) rectangle (11.24, 1.18);

\draw[ink!75, line width=0.7pt]  (5.78, 2.38) -- (11.24, 2.38);
\draw[midgray!45, line width=0.45pt] (5.78, 1.78) -- (11.24, 1.78);
\draw[midgray!45, line width=0.45pt] (5.78, 1.18) -- (11.24, 1.18);
\draw[ink!75, line width=0.7pt]  (5.78, 0.58) -- (11.24, 0.58);

\draw[okblue, line width=1.1pt] (5.84, 2.08) -- (6.18, 2.08);
\node[anchor=west, font=\fontsize{6.5}{7.5}\selectfont] at (6.26, 2.08)
    {\textbf{Adaptive} $\hat{\boldsymbol{\theta}}_k = [R_{0,k}, Q_{\text{eff},k}]^\top$ (online EKF)};

\draw[ink!75, line width=1.1pt] (5.84, 1.48) -- (6.18, 1.48);
\node[anchor=west, font=\fontsize{6.5}{7.5}\selectfont] at (6.26, 1.48)
    {\textbf{States} $\hat{\mathbf{x}}_k = [z_k, U_{1,k}, U_{2,k}, V_{h,k}]^\top$ (fixed $R_i, C_i$)};

\draw[okgreen, dashed, line width=0.75pt, fill=okgreen!12] (5.84, 0.78) rectangle (6.18, 0.98);
\node[anchor=west, font=\fontsize{6.5}{7.5}\selectfont] at (6.26, 0.88)
    {\textbf{Passive residual} $\delta\hat{V}_k \equiv \delta\hat{V}_{t,\text{comp},k}$ ($I_k\,\delta\hat{V}_k \le 0$)};

% =========================================================================
% PANEL (c): OCV slope & LFP observability (x = 11.65 .. 17.00)
% =========================================================================
\node[anchor=south west, font=\fontsize{8.0}{9.4}\selectfont] at (11.65, 5.45)
    {\textbf{(c)} OCV slope \& LFP observability};

\begin{axis}[
    at={(12.24cm, 0.68cm)},
    anchor=south west,
    scale only axis,
    width=4.44cm,
    height=4.50cm,
    axis lines=left,
    xmin=0, xmax=100,
    ymin=2.0, ymax=4.58,
    xtick=\empty, ytick=\empty,
    xlabel={State of charge $z$},
    ylabel={Open-circuit voltage $V_{\text{ocv}}(z)$},
    xlabel style={font=\fontsize{7.5}{8.8}\selectfont, text=ink, yshift=3pt},
    ylabel style={font=\fontsize{7.5}{8.8}\selectfont, text=ink, yshift=-6pt},
    axis line style={draw=ink, line width=0.65pt, -{Stealth[length=1.4mm]}},
    clip=false
]
    % Soft gradient plateau band over 20-80%
    \shade[top color=okblue!7, bottom color=lightbg!40] (axis cs:20, 2.04) rectangle (axis cs:80, 4.48);
    \node[anchor=north, align=center, font=\fontsize{6.4}{7.4}\selectfont, text=midgray!90!black]
        at (axis cs:50, 4.44) {Phase-transition plateau\\($\partial V_{\text{ocv}}/\partial z \approx 0$)};

    % Highlighted observability projection zones
    \fill[okver!11] (axis cs:25, 3.16) rectangle (axis cs:57, 3.46);
    \fill[okver!5]  (axis cs:25, 2.93) rectangle (axis cs:57, 3.16);

    % Shaded LFP hysteresis envelope
    \addplot[draw=none, fill=okver!13] coordinates {""" + lfp_band_poly + r"""} -- cycle;

    % NMC curve (navy blue)
    \addplot[color=okblue, line width=1.0pt] coordinates {""" + data["nmc_ocv"] + r"""};
    \node[anchor=south east, font=\fontsize{7.1}{8.1}\selectfont\bfseries, text=okblue]
        at (axis cs:99, 4.21) {NMC};

    % LFP curve (rust solid) & hysteresis envelope (dashed)
    \addplot[color=okver, line width=1.0pt] coordinates {""" + data["lfp_ocv"] + r"""};
    \node[anchor=south east, font=\fontsize{7.1}{8.1}\selectfont\bfseries, text=okver]
        at (axis cs:99, 3.61) {LFP};

    \addplot[color=okver, dashed, line width=0.5pt] coordinates {""" + data["lfp_env_hi"] + r"""};
    \addplot[color=okver, dashed, line width=0.5pt] coordinates {""" + data["lfp_env_lo"] + r"""};
    \node[anchor=north, align=center, font=\fontsize{6.5}{7.5}\selectfont, text=okver] (hystlbl)
        at (axis cs:74, 2.58) {Hysteresis loop\\($\pm M_0$)};
    \draw[-{Stealth[length=1.15mm]}, line width=0.55pt, draw=okver] (hystlbl.north) -- (axis cs:74, 3.27);

    % Observability projection guides + curve intersection dots
    \draw[ink!60, densely dashed, line width=0.45pt] (axis cs:25, 3.16) -- (axis cs:57, 3.16);
    \draw[ink!60, densely dashed, line width=0.45pt] (axis cs:25, 3.46) -- (axis cs:57, 3.46);
    \draw[ink!60, densely dashed, line width=0.45pt] (axis cs:25, 3.16) -- (axis cs:25, 2.90);
    \draw[ink!60, densely dashed, line width=0.45pt] (axis cs:57, 3.46) -- (axis cs:57, 2.90);

    \filldraw[fill=okver, draw=white, line width=0.45pt] (axis cs:25, 3.16) circle (1.35pt);
    \filldraw[fill=okver, draw=white, line width=0.45pt] (axis cs:57, 3.46) circle (1.35pt);

    \draw[{Stealth[length=1.1mm]}-{Stealth[length=1.1mm]}, line width=0.65pt, draw=ink]
        (axis cs:25, 3.16) -- (axis cs:25, 3.46);
    \node[anchor=south west, align=left, font=\fontsize{6.5}{7.5}\selectfont, text=ink]
        at (axis cs:23, 3.49) {Voltage error $\Delta V$};

    \draw[{Stealth[length=1.1mm]}-{Stealth[length=1.1mm]}, line width=0.65pt, draw=ink]
        (axis cs:25, 2.93) -- (axis cs:57, 2.93);
    \node[anchor=north, align=center, font=\fontsize{6.5}{7.5}\selectfont, text=ink]
        at (axis cs:41, 2.86) {Amplified SOC\\uncertainty $\Delta z$};
\end{axis}

\end{tikzpicture}
\end{document}
"""


def get_etran_framework_tex():
    """Return polished academic left-to-right PIDKF schematic for Fig. 3 (17.0 cm width)."""
    return r"""\documentclass[10pt]{article}
\usepackage[paperwidth=17.6cm,paperheight=6.3cm,margin=0.3cm]{geometry}
\pagestyle{empty}
\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb}
\usepackage{mathptmx}
\usepackage{xcolor}
\usepackage{tikz}
\usetikzlibrary{arrows.meta}

\pgfdeclarelayer{bg}
\pgfsetlayers{bg,main}

% Restrained academic palette
\definecolor{ink}{RGB}{35,35,35}
\definecolor{midgray}{RGB}{120,125,130}
\definecolor{lightbg}{RGB}{246,247,249}
\definecolor{okblue}{RGB}{0,98,155}
\definecolor{okver}{RGB}{185,65,20}
\definecolor{okgreen}{RGB}{0,130,95}

\newsavebox{\sigmasym}
\savebox{\sigmasym}{\fontsize{8.5}{9.5}\selectfont$\Sigma$}

\begin{document}\noindent
\begin{tikzpicture}[
    x=1cm, y=1cm,
    >=Stealth,
    text=ink,
    font=\fontsize{7.8}{9.2}\selectfont,
    gblk/.style={
        draw=ink!80, line width=0.6pt, rounded corners=1.2pt,
        top color=midgray!12, bottom color=white,
        path picture={\fill[ink!75] (path picture bounding box.north west) rectangle ([xshift=0.07cm]path picture bounding box.south west);},
        align=center
    },
    bblk/.style={
        draw=okblue, line width=0.6pt, rounded corners=1.2pt,
        top color=okblue!8, bottom color=white,
        path picture={\fill[okblue!85] (path picture bounding box.north west) rectangle ([xshift=0.07cm]path picture bounding box.south west);},
        align=center
    },
    nblk/.style={
        draw=okgreen, line width=0.6pt, rounded corners=1.2pt,
        top color=okgreen!14, bottom color=okgreen!3,
        path picture={\fill[okgreen!85] (path picture bounding box.north west) rectangle ([xshift=0.07cm]path picture bounding box.south west);},
        align=center
    },
    arr/.style={-{Stealth[length=1.5mm]}, line width=0.7pt, draw=ink},
]

% 1. Lithium-Ion Cell block (aligned horizontally at y = 3.55)
\node[gblk, text width=2.04cm, minimum width=2.14cm, minimum height=1.10cm] (cell) at (1.07, 3.55)
    {\hyphenpenalty=10000\exhyphenpenalty=10000\textbf{Lithium-Ion Cell}\\{\fontsize{6.7}{7.8}\selectfont Electro-thermal \&\\aging dynamics}};

% 2. Blue group container: Dual Extended Kalman Filter (soft vertical gradient)
\shade[top color=okblue!9, bottom color=okblue!2, draw=okblue, line width=0.6pt, rounded corners=1.5pt]
    (4.15, 1.45) rectangle (8.15, 4.85);
\node[anchor=north west, font=\fontsize{7.4}{8.6}\selectfont\bfseries, text=okblue]
    at (4.22, 4.76) {Dual Extended Kalman Filter};

\node[bblk, text width=3.10cm, minimum height=0.88cm] (sfilt) at (6.32, 3.55)
    {\textbf{State EKF}\\{\fontsize{6.9}{8.0}\selectfont $\hat{\mathbf{x}}_k = [z_k,\; U_{1,k},\; U_{2,k},\; V_{h,k}]^\top$}};
\node[bblk, text width=3.10cm, minimum height=0.76cm] (pfilt) at (6.32, 2.20)
    {\textbf{Parameter EKF}\\{\fontsize{6.9}{8.0}\selectfont $\hat{\boldsymbol{\theta}}_k = [R_{0,k},\; Q_{\text{eff},k}]^\top$}};

% Bidirectional interaction between filters
\draw[{Stealth[length=1.15mm]}-{Stealth[length=1.15mm]}, line width=0.6pt, draw=okblue]
    (pfilt.north) -- (sfilt.south);

% Horizontal Measurement arrow from cell -> State EKF
\draw[arr] (cell.east) -- (sfilt.west);
\node[anchor=south, align=center, font=\fontsize{6.8}{7.9}\selectfont]
    at (3.14, 3.64) {Measured\\$I_k,\; T_k,\; V_{t,k}$};

% 3. Dashed stage container: Exogenously Decoupled Voltage Predictor (soft gradient)
\shade[top color=okgreen!7, bottom color=lightbg!50, draw=ink!60, dashed, line width=0.55pt, rounded corners=1.5pt]
    (8.55, 1.18) rectangle (14.35, 4.85);
\node[anchor=north west, font=\fontsize{7.5}{8.6}\selectfont\bfseries, text=ink!85]
    at (8.66, 4.76) {Exogenously Decoupled Voltage Predictor};

\node[bblk, text width=2.36cm, minimum height=0.84cm] (phys) at (10.05, 3.55)
    {\textbf{Physics Model}\\{\fontsize{6.8}{7.9}\selectfont 2-RC + hyst.\ $\hat{V}_{t,\text{phys},k}$}};

\node[nblk, text width=2.22cm, minimum height=0.80cm] (nn) at (10.05, 2.20)
    {\textbf{Residual MLP}\\{\fontsize{6.8}{7.9}\selectfont network $g_{\boldsymbol{\phi}}(\boldsymbol{\xi}_k)$}};

\node[nblk, text width=2.28cm, minimum height=0.80cm] (pass) at (12.80, 2.20)
    {\textbf{Passivity Projection}\\{\fontsize{6.8}{7.9}\selectfont $I_k \cdot \delta\hat{V}_{t,\text{comp},k} \le 0$}};

% Offset shadows on background layer for tactile depth
\begin{pgfonlayer}{bg}
    \foreach \nd in {cell, sfilt, pfilt, phys, nn, pass} {
        \fill[ink!8, rounded corners=1.2pt]
            ([xshift=0.04cm,yshift=-0.04cm]\nd.south west) rectangle ([xshift=0.04cm,yshift=-0.04cm]\nd.north east);
    }
\end{pgfonlayer}

% Forward signals into Physics Model & Residual MLP
\draw[arr, draw=okblue] (sfilt.east) -- (phys.west);
\draw[arr, draw=okblue] (pfilt.east) -- (8.31, 2.20) -- (8.31, 3.33) -- (phys.west |- 0, 3.33);
\fill[okblue] (8.31, 2.20) circle (1.2pt);

\draw[arr, draw=okgreen] (8.31, 3.55) -- (8.46, 3.55) -- (8.46, 2.20) -- (nn.west);
\fill[okgreen] (8.31, 3.55) circle (1.2pt);

% Compact feature vector input cleanly inside stage box
\node[anchor=center, align=center, inner sep=1pt, font=\fontsize{6.5}{7.5}\selectfont, text=ink]
    (nnin) at (11.35, 1.41) {Features $\boldsymbol{\xi}_k = [I_k,\; T_k,\; \hat{\mathbf{x}}_k^-,\; \hat{R}_{0,k}^-]^\top$};
\draw[-{Stealth[length=1.1mm]}, line width=0.55pt, draw=okgreen] (10.05, 1.56) -- (nn.south);
\draw[arr, draw=okgreen] (nn.east) -- (pass.west);

% 4. Double-ringed summing junction Sigma1 & comparator Sigma2
\filldraw[fill=okblue!12, draw=ink!60, line width=0.45pt] (12.80, 3.55) circle (0.26);
\filldraw[fill=white, draw=ink, line width=0.55pt] (12.80, 3.55) circle (0.205);
\node at (12.80, 3.55) {\usebox{\sigmasym}};
\draw[arr, draw=okblue] (phys.east) -- (12.54, 3.55);
\draw[arr, draw=okgreen] (pass.north) -- (12.80, 3.29);
\node[font=\fontsize{6.8}{7.8}\selectfont] at (12.40, 3.71) {$+$};
\node[font=\fontsize{6.8}{7.8}\selectfont] at (12.96, 3.16) {$+$};

\filldraw[fill=ink!8, draw=ink!60, line width=0.45pt] (15.25, 3.55) circle (0.26);
\filldraw[fill=white, draw=ink, line width=0.55pt] (15.25, 3.55) circle (0.205);
\node at (15.25, 3.55) {\usebox{\sigmasym}};
\draw[arr] (13.06, 3.55) -- (14.99, 3.55);
\node[anchor=south, font=\fontsize{7.0}{8.0}\selectfont] at (14.02, 3.63) {$\hat{V}_{t,k}$};
\node[font=\fontsize{6.8}{7.8}\selectfont] at (14.85, 3.71) {$-$};
\node[font=\fontsize{6.8}{7.8}\selectfont] at (15.63, 3.71) {$+$};

% 5. Top BMS output rail with pill badge
\draw[arr, draw=okblue] (7.85, 0 |- sfilt.north) -- (7.85, 5.26) -- (16.95, 5.26);
\node[anchor=south east, fill=okblue!10, draw=okblue!60, line width=0.5pt,
      rounded corners=1.2pt, inner xsep=3.5pt, inner ysep=1.5pt,
      font=\fontsize{7.3}{8.4}\selectfont\bfseries, text=okblue]
    at (16.92, 5.34) {SOC estimate $\hat{z}_k \to$ BMS};
\node[anchor=south west, font=\fontsize{6.8}{7.8}\selectfont, text=ink!80]
    at (7.96, 5.34) {Zero-current gain freeze ($|I_k| < I_{\text{th}} \Rightarrow \mathbf{K}_k = \mathbf{0}$)};

% INNER BOTTOM (y = 0.86): innovation & physics-only Jacobian note
\draw[arr, dashed, draw=okblue]
    (15.25, 3.29) -- (15.25, 0.86) -- (4.40, 0.86) -- (4.40, 3.42) -- (sfilt.west |- 0, 3.42);
\draw[arr, dashed, draw=okblue] (4.40, 2.20) -- (pfilt.west);
\fill[okblue] (4.40, 2.20) circle (1.2pt);
\node[anchor=center, fill=white, inner sep=2pt, font=\fontsize{6.8}{7.8}\selectfont, text=okblue]
    at (10.15, 0.86) {\textbf{Innovation $e_{v,k} = V_{t,k} - \hat{V}_{t,k}$} (Physics-only Jacobian: $\mathbf{H}_k \equiv \partial\hat{V}_{t,\text{phys},k}/\partial\mathbf{x}_k,\;\; \partial\delta\hat{V}_{t,\text{comp},k}/\partial\mathbf{x}_k \equiv \mathbf{0}$)};

% OUTER BOTTOM (y = 0.40): measured terminal voltage
\draw[arr] (cell.south) -- (1.07, 0.40) -- (15.88, 0.40) -- (15.88, 3.55) -- (15.51, 3.55);
\node[anchor=center, fill=white, inner sep=2pt, font=\fontsize{6.9}{8.0}\selectfont]
    at (8.40, 0.40) {Measured terminal voltage $V_{t,k}$};

\end{tikzpicture}
\end{document}
"""


def build_etransportation_fig1(out_dir):
    """Build polished conceptual Fig. 2 strictly in out_dir."""
    data = build_pgfplots_data()
    tex = get_etran_mechanism_tex(data)
    with tempfile.TemporaryDirectory() as tmpdir:
        compile_vector_and_png(tex, "fig2", [tmpdir, out_dir], dpi=600)


def build_etransportation_fig2(out_dir=None):
    """Build polished conceptual Fig. 3 strictly in out_dir."""
    if out_dir is None:
        ws_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        out_dir = os.path.join(ws_root, "submission_etransportation")
    tex = get_etran_framework_tex()
    with tempfile.TemporaryDirectory() as tmpdir:
        compile_vector_and_png(tex, "fig3", [tmpdir, out_dir], dpi=600)


if __name__ == "__main__":
    ws_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    etran_dir = os.path.join(ws_root, "submission_etransportation")
    build_etransportation_fig1(etran_dir)
    build_etransportation_fig2(etran_dir)
