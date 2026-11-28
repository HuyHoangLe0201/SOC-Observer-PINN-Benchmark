"""
Synchronized Vector Schematics (Figs. 1-3) for Applied Energy (Elsevier) matching
the Canonical Four-Pillar PIDKF-v14 architecture:
  - Fig. 1: Paradigm timeline & Four-Pillar PIDKF positioning across EV & BESS BMS.
  - Fig. 2: (a) Coupled electro-thermal-aging dynamics, (b) Orthogonal scale &
            Butler-Volmer 2-RC + hysteresis circuit, (c) OCV slope & observability.
  - Fig. 3: Four-Pillar PIDKF closed-loop observer architecture (Pillars I-IV)
            with single-phase Clarke subgradient in C_x and shielded physical C_theta.
Outputs to submission_applied_energy/, submission_applied_energy/latex_source/, and results/.
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_conceptual_figures import build_pgfplots_data, compile_vector_and_png


def get_applied_energy_timeline_tex():
    """Return synchronized LaTeX + TikZ source for Fig. 1 (17.0 cm width)."""
    return r"""\documentclass[10pt]{article}
\usepackage[paperwidth=17.6cm,paperheight=6.2cm,margin=0.3cm]{geometry}
\pagestyle{empty}
\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb}
\usepackage{mathptmx}
\usepackage{xcolor}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,decorations.pathreplacing}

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
]

\foreach \xzero/\xone in {0.00/3.20, 3.45/6.65, 6.90/10.10} {
    \fill[ink!8, rounded corners=1.5pt] (\xzero+0.04, 3.00) rectangle (\xone+0.04, 4.54);
    \shade[top color=okblue!9, bottom color=white, rounded corners=1.5pt]
        (\xzero, 3.04) rectangle (\xone, 4.58);
    \begin{scope}
        \clip[rounded corners=1.5pt] (\xzero, 3.04) rectangle (\xone, 4.58);
        \fill[okblue!85] (\xzero, 4.49) rectangle (\xone, 4.58);
    \end{scope}
    \draw[okblue!70, line width=0.55pt, rounded corners=1.5pt] (\xzero, 3.04) rectangle (\xone, 4.58);
}

\fill[ink!10, rounded corners=1.5pt] (10.39, 3.00) rectangle (13.59, 4.54);
\shade[top color=okgreen!16, bottom color=okgreen!3, rounded corners=1.5pt]
    (10.35, 3.04) rectangle (13.55, 4.58);
\begin{scope}
    \clip[rounded corners=1.5pt] (10.35, 3.04) rectangle (13.55, 4.58);
    \fill[okgreen] (10.35, 4.48) rectangle (13.55, 4.58);
\end{scope}
\draw[okgreen, line width=0.95pt, rounded corners=1.5pt] (10.35, 3.04) rectangle (13.55, 4.58);

\fill[ink!7, rounded corners=1.5pt] (13.84, 3.00) rectangle (17.04, 4.54);
\shade[top color=midgray!14, bottom color=white, rounded corners=1.5pt]
    (13.80, 3.04) rectangle (17.00, 4.58);
\begin{scope}
    \clip[rounded corners=1.5pt] (13.80, 3.04) rectangle (17.00, 4.58);
    \fill[midgray!70] (13.80, 4.49) rectangle (17.00, 4.58);
\end{scope}
\draw[midgray!80, dashed, line width=0.6pt, rounded corners=1.5pt] (13.80, 3.04) rectangle (17.00, 4.58);

\node[anchor=center, align=center, text width=2.92cm] at (1.60, 3.78)
    {\hyphenpenalty=10000\exhyphenpenalty=10000{\fontsize{7.4}{8.5}\selectfont\bfseries Electrochemical Models}\\[3.5pt]{\fontsize{6.8}{8.0}\selectfont\color{ink!85}First-principles P2D and\\single-particle PDEs}};

\node[anchor=center, align=center, text width=2.92cm] at (5.05, 3.78)
    {\hyphenpenalty=10000\exhyphenpenalty=10000{\fontsize{7.4}{8.5}\selectfont\bfseries Model-Based Observers}\\[3.5pt]{\fontsize{6.8}{8.0}\selectfont\color{ink!85}Lumped equivalent-circuit\\EKF, UKF, DEKF, SMO}};

\node[anchor=center, align=center, text width=2.92cm] at (8.50, 3.78)
    {\hyphenpenalty=10000\exhyphenpenalty=10000{\fontsize{7.4}{8.5}\selectfont\bfseries Data-Driven \& Hybrid}\\[3.5pt]{\fontsize{6.8}{8.0}\selectfont\color{ink!85}Sequence networks, PINNs,\\and coupled NN--KF}};

\node[anchor=center, align=center, text width=2.98cm] at (11.95, 3.78)
    {\hyphenpenalty=10000\exhyphenpenalty=10000{\fontsize{7.4}{8.5}\selectfont\bfseries\color{okgreen!85!black}Four-Pillar PIDKF}\\[3.5pt]{\fontsize{6.75}{7.9}\selectfont\color{ink}Co-designed kinetic dual KF\\\& passive neural residual}};

\node[anchor=center, align=center, text width=2.92cm] at (15.40, 3.78)
    {\hyphenpenalty=10000\exhyphenpenalty=10000{\fontsize{7.4}{8.5}\selectfont\bfseries Next-Gen EV \& BESS}\\[3.5pt]{\fontsize{6.8}{8.0}\selectfont\color{ink!85}Grid-scale edge--cloud and\\post-lithium control}};

\fill[midgray!18] (0.00, 2.53) rectangle (16.82, 2.61);
\draw[midgray!50, line width=0.4pt] (0.00, 2.61) -- (16.82, 2.61) (0.00, 2.53) -- (16.82, 2.53);
\draw[-{Stealth[length=2.1mm, width=1.6mm]}, line width=0.8pt, draw=midgray!90!black] (16.50, 2.57) -- (17.06, 2.57);

\foreach \xc/\yr in {1.60/{1990s--2000s}, 5.05/{2000s--2010s}, 8.50/{2018--2025}} {
    \draw[okblue!75, line width=0.55pt] (\xc, 3.04) -- (\xc, 2.74);
    \draw[okver!75, line width=0.55pt] (\xc, 2.40) -- (\xc, 2.10);
    \filldraw[fill=white, draw=okblue!80, line width=0.6pt] (\xc, 3.04) circle (1.5pt);
    \filldraw[fill=white, draw=okver!80, line width=0.6pt] (\xc, 2.10) circle (1.5pt);
    \fill[ink!8, rounded corners=1.5pt] (\xc-0.985, 2.37) rectangle (\xc+1.065, 2.71);
    \shade[top color=white, bottom color=okblue!8, rounded corners=1.5pt]
        (\xc-1.025, 2.40) rectangle (\xc+1.025, 2.74);
    \draw[okblue!75, line width=0.6pt, rounded corners=1.5pt]
        (\xc-1.025, 2.40) rectangle (\xc+1.025, 2.74);
    \node[font=\fontsize{7.1}{8.1}\selectfont\bfseries, text=ink] at (\xc, 2.57) {\yr};
}

\draw[okgreen, line width=0.65pt] (11.95, 3.04) -- (11.95, 2.74);
\draw[okgreen, line width=0.65pt] (11.95, 2.40) -- (11.95, 2.10);
\filldraw[fill=white, draw=okgreen, line width=0.65pt] (11.95, 3.04) circle (1.5pt);
\filldraw[fill=white, draw=okgreen, line width=0.65pt] (11.95, 2.10) circle (1.5pt);
\fill[ink!10, rounded corners=1.5pt] (10.965, 2.37) rectangle (13.015, 2.71);
\fill[okgreen, rounded corners=1.5pt] (10.925, 2.40) rectangle (12.975, 2.74);
\draw[okgreen!80!black, line width=0.75pt, rounded corners=1.5pt] (10.925, 2.40) rectangle (12.975, 2.74);
\node[font=\fontsize{7.2}{8.2}\selectfont\bfseries, text=white] at (11.95, 2.57) {2026};

\draw[midgray!85, line width=0.55pt] (15.40, 3.04) -- (15.40, 2.74);
\draw[midgray!85, line width=0.55pt] (15.40, 2.40) -- (15.40, 2.10);
\filldraw[fill=white, draw=midgray!85, line width=0.6pt] (15.40, 3.04) circle (1.5pt);
\filldraw[fill=white, draw=midgray!85, line width=0.6pt] (15.40, 2.10) circle (1.5pt);
\fill[ink!7, rounded corners=1.5pt] (14.415, 2.37) rectangle (16.465, 2.71);
\shade[top color=white, bottom color=lightbg, rounded corners=1.5pt]
    (14.375, 2.40) rectangle (16.425, 2.74);
\draw[midgray!85, dashed, line width=0.6pt, rounded corners=1.5pt]
    (14.375, 2.40) rectangle (16.425, 2.74);
\node[font=\fontsize{7.1}{8.1}\selectfont\bfseries, text=ink] at (15.40, 2.57) {2027--2030+};

\foreach \xzero/\xone in {0.00/3.20, 3.45/6.65, 6.90/10.10} {
    \fill[ink!7, rounded corners=1.5pt] (\xzero+0.04, 0.62) rectangle (\xone+0.04, 2.06);
    \shade[top color=okver!10, bottom color=white, rounded corners=1.5pt]
        (\xzero, 0.66) rectangle (\xone, 2.10);
    \begin{scope}
        \clip[rounded corners=1.5pt] (\xzero, 0.66) rectangle (\xone, 2.10);
        \fill[okver!85] (\xzero, 0.66) rectangle (\xzero+0.07, 2.10);
    \end{scope}
    \draw[okver!70, line width=0.55pt, rounded corners=1.5pt] (\xzero, 0.66) rectangle (\xone, 2.10);
}

\fill[ink!10, rounded corners=1.5pt] (10.39, 0.62) rectangle (13.59, 2.06);
\shade[top color=okgreen!15, bottom color=okgreen!3, rounded corners=1.5pt]
    (10.35, 0.66) rectangle (13.55, 2.10);
\begin{scope}
    \clip[rounded corners=1.5pt] (10.35, 0.66) rectangle (13.55, 2.10);
    \fill[okgreen] (10.35, 0.66) rectangle (10.42, 2.10);
\end{scope}
\draw[okgreen, line width=0.9pt, rounded corners=1.5pt] (10.35, 0.66) rectangle (13.55, 2.10);

\fill[ink!7, rounded corners=1.5pt] (13.84, 0.62) rectangle (17.04, 2.06);
\shade[top color=okblue!7, bottom color=white, rounded corners=1.5pt]
    (13.80, 0.66) rectangle (17.00, 2.10);
\begin{scope}
    \clip[rounded corners=1.5pt] (13.80, 0.66) rectangle (17.00, 2.10);
    \fill[midgray!70] (13.80, 0.66) rectangle (13.87, 2.10);
\end{scope}
\draw[midgray!80, dashed, line width=0.55pt, rounded corners=1.5pt] (13.80, 0.66) rectangle (17.00, 2.10);

\node[anchor=center, align=center, text width=2.94cm] at (1.63, 1.38)
    {\hyphenpenalty=10000\exhyphenpenalty=10000{\color{okver}\fontsize{7.2}{8.3}\selectfont\bfseries Computational bottleneck}\\[3pt]{\fontsize{6.75}{7.9}\selectfont Too heavy for real-time\\onboard microcontrollers}};

\node[anchor=center, align=center, text width=2.94cm] at (5.08, 1.38)
    {\hyphenpenalty=10000\exhyphenpenalty=10000{\color{okver}\fontsize{7.2}{8.3}\selectfont\bfseries Parameter \& plateau drift}\\[3pt]{\fontsize{6.75}{7.9}\selectfont Priors drift with aging;\\flat LFP OCV masks SOC}};

\node[anchor=center, align=center, text width=2.94cm] at (8.53, 1.38)
    {\hyphenpenalty=10000\exhyphenpenalty=10000{\color{okver}\fontsize{7.2}{8.3}\selectfont\bfseries Kalman gain instability}\\[3pt]{\fontsize{6.75}{7.9}\selectfont Unshielded gradients perturb\\parameter sensitivity}};

\node[anchor=center, align=center, text width=2.96cm] at (11.98, 1.38)
    {\hyphenpenalty=10000\exhyphenpenalty=10000{\color{okgreen!85!black}\fontsize{7.2}{8.3}\selectfont\bfseries Stable all-climate BMS}\\[3pt]{\fontsize{6.75}{7.9}\selectfont Shields parameter gains across\\aging, LFP \& onboard MCUs}};

\node[anchor=center, align=center, text width=2.94cm] at (15.43, 1.38)
    {\hyphenpenalty=10000\exhyphenpenalty=10000{\color{ink}\fontsize{7.2}{8.3}\selectfont\bfseries Future research horizons}\\[3pt]{\fontsize{6.75}{7.9}\selectfont Multi-cycle LFP capacity,\\post-Li cells \& cloud twins}};

\draw[decorate, decoration={brace, amplitude=3.5pt, mirror}, draw=midgray, line width=0.55pt]
    (0.05, 0.45) -- (10.05, 0.45);
\node[anchor=north, fill=lightbg, rounded corners=1pt, inner xsep=4pt, inner ysep=1.5pt, font=\fontsize{7.6}{9.0}\selectfont]
    at (5.05, 0.21) {\textbf{(a)} Prior estimation paradigms and deployment bottlenecks};

\draw[decorate, decoration={brace, amplitude=3.5pt, mirror}, draw=midgray, line width=0.55pt]
    (10.35, 0.45) -- (13.55, 0.45);
\node[anchor=north, fill=okgreen!8, rounded corners=1pt, inner xsep=4pt, inner ysep=1.5pt, font=\fontsize{7.6}{9.0}\selectfont]
    at (11.95, 0.21) {\textbf{(b)} Proposed PIDKF};

\draw[decorate, decoration={brace, amplitude=3.5pt, mirror}, draw=midgray, line width=0.55pt]
    (13.80, 0.45) -- (17.00, 0.45);
\node[anchor=north, fill=lightbg, rounded corners=1pt, inner xsep=4pt, inner ysep=1.5pt, font=\fontsize{7.6}{9.0}\selectfont]
    at (15.40, 0.21) {\textbf{(c)} Future outlook};

\end{tikzpicture}
\end{document}
"""


def get_applied_energy_mechanism_tex(data):
    """Return synchronized LaTeX + PGFPlots source for Fig. 2 (17.0 cm width)."""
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

\draw[midgray!40, line width=0.5pt] (5.55, 0.30) -- (5.55, 5.35);
\draw[midgray!40, line width=0.5pt] (11.45, 0.30) -- (11.45, 5.35);

% PANEL (a): Coupled electro-thermal-aging dynamics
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
    {\hyphenpenalty=10000\exhyphenpenalty=10000\textbf{Scale Parameters}\\[1.5pt]{\fontsize{6.6}{7.6}\selectfont Impedance $s_{\Omega}, s_{\text{pol}}$\\\& capacity $\hat{Q}_k$}};

\begin{pgfonlayer}{bg}
    \foreach \nd in {nth, nag, nel} {
        \fill[ink!8, rounded corners=1.2pt]
            ([xshift=0.04cm,yshift=-0.04cm]\nd.south west) rectangle ([xshift=0.04cm,yshift=-0.04cm]\nd.north east);
    }
\end{pgfonlayer}

\node[draw=midgray!55, line width=0.5pt, circle, fill=lightbg!95,
      minimum size=0.80cm, inner sep=0pt, align=center, font=\fontsize{5.6}{6.4}\selectfont, text=ink!75]
    (chub) at (2.70, 2.90) {Coupled\\loop};
\draw[midgray!45, densely dashed, line width=0.4pt] (2.70, 2.90) circle (0.46cm);

\draw[arr, draw=okver] (3.60, 4.03) to[out=-105, in=120] (nel.north);
\node[anchor=south west, align=left, font=\fontsize{6.3}{7.3}\selectfont, text=okver] at (3.94, 2.74)
    {Arrhenius + BV\\($\tau_i, R_i$ growth)};

\draw[arr, draw=ink!75] (nag.north) to[out=60, in=-75] (1.80, 4.03);
\node[anchor=south east, align=right, font=\fontsize{6.3}{7.3}\selectfont, text=ink!85] at (1.44, 2.74)
    {Thermal--kinetic\\aging stress};

\draw[arr, draw=okver] (nag.east) -- (nel.west);
\node[anchor=north, align=center, font=\fontsize{6.5}{7.5}\selectfont, text=okver] at (2.70, 0.78)
    {Irreversible drift ($s_{\Omega}, s_{\text{pol}}\uparrow,\; \hat{Q}_k\downarrow$)};

% PANEL (b): Orthogonal scale & Butler-Volmer equivalent-circuit model
\node[anchor=south west, font=\fontsize{8.0}{9.4}\selectfont] at (5.75, 5.45)
    {\textbf{(b)} Scale-parameterized ECM \& hysteresis};

\shade[top color=lightbg!85, bottom color=white, draw=midgray!35, line width=0.45pt, rounded corners=2pt]
    (5.76, 2.66) rectangle (11.28, 5.14);

\draw[ink, line width=0.6pt] (6.12, 2.98) -- (6.12, 3.32);
\draw[ink, line width=0.6pt, fill=white] (6.12, 3.68) circle (0.36);
\node[align=center, font=\fontsize{5.9}{6.8}\selectfont] at (6.12, 3.68) {OCV\\[-1pt]($z_{\text{ocv}}$)};
\draw[ink, line width=0.6pt] (6.12, 4.04) -- (6.12, 4.38) -- (6.52, 4.38);
\draw[-{Stealth[length=1.2mm]}, line width=0.55pt, draw=ink] (6.18, 4.54) -- (6.46, 4.54);
\node[font=\fontsize{6.8}{7.6}\selectfont] at (6.32, 4.70) {$I_k$};

\draw[okblue, line width=0.8pt]
    (6.52, 4.38) -- (6.60, 4.52) -- (6.70, 4.24) -- (6.80, 4.52) -- (6.90, 4.24) -- (7.00, 4.52) -- (7.08, 4.38);
\draw[-{Stealth[length=1.1mm]}, line width=0.55pt, draw=okblue] (6.60, 4.16) -- (7.00, 4.62);
\node[font=\fontsize{7.1}{8.0}\selectfont, text=okblue] at (6.80, 4.82) {$\hat{R}_{0,k}$};

\draw[ink, line width=0.6pt] (7.08, 4.38) -- (7.30, 4.38);
\draw[ink!75, line width=0.55pt] (7.30, 4.38) -- (7.30, 4.64) -- (7.40, 4.64);
\draw[ink!75, line width=0.55pt] (7.40, 4.64) -- (7.46, 4.76) -- (7.54, 4.52) -- (7.62, 4.76) -- (7.70, 4.52) -- (7.76, 4.64) -- (7.90, 4.64) -- (7.90, 4.38);
\draw[ink!75, line width=0.55pt] (7.30, 4.38) -- (7.30, 4.10) -- (7.54, 4.10);
\draw[ink!75, line width=0.85pt] (7.54, 4.24) -- (7.54, 3.96);
\draw[ink!75, line width=0.85pt] (7.66, 4.24) -- (7.66, 3.96);
\draw[ink!75, line width=0.55pt] (7.66, 4.10) -- (7.90, 4.10) -- (7.90, 4.38);
\node[font=\fontsize{6.6}{7.4}\selectfont, text=okblue!85!black] at (7.60, 4.94) {$\tilde{R}_1, C_1$};
\node[font=\fontsize{6.8}{7.6}\selectfont, text=ink!80] at (7.60, 3.68) {$U_{1,k}$};

\draw[ink, line width=0.6pt] (7.90, 4.38) -- (8.12, 4.38);
\draw[ink!75, line width=0.55pt] (8.12, 4.38) -- (8.12, 4.64) -- (8.22, 4.64);
\draw[ink!75, line width=0.55pt] (8.22, 4.64) -- (8.28, 4.76) -- (8.36, 4.52) -- (8.44, 4.76) -- (8.52, 4.52) -- (8.58, 4.64) -- (8.72, 4.64) -- (8.72, 4.38);
\draw[ink!75, line width=0.55pt] (8.12, 4.38) -- (8.12, 4.10) -- (8.36, 4.10);
\draw[ink!75, line width=0.85pt] (8.36, 4.24) -- (8.36, 3.96);
\draw[ink!75, line width=0.85pt] (8.48, 4.24) -- (8.48, 3.96);
\draw[ink!75, line width=0.55pt] (8.48, 4.10) -- (8.72, 4.10) -- (8.72, 4.38);
\node[font=\fontsize{6.6}{7.4}\selectfont, text=okblue!85!black] at (8.42, 4.94) {$\tilde{R}_2, C_2$};
\node[font=\fontsize{6.8}{7.6}\selectfont, text=ink!80] at (8.42, 3.68) {$U_{2,k}$};

\draw[ink, line width=0.6pt] (8.72, 4.38) -- (8.94, 4.38);
\fill[ink!8, rounded corners=0.8pt] (8.97, 4.11) rectangle (9.51, 4.59);
\draw[okblue, line width=0.6pt, rounded corners=0.8pt, top color=okblue!16, bottom color=okblue!3]
    (8.94, 4.14) rectangle (9.48, 4.62);
\node[font=\fontsize{7.2}{8.0}\selectfont, text=okblue] at (9.21, 4.38) {$V_{h,k}$};

\draw[ink, line width=0.6pt] (9.48, 4.38) -- (9.70, 4.38);
\fill[ink!8, rounded corners=0.8pt] (9.73, 4.07) rectangle (10.55, 4.63);
\draw[okgreen, dashed, line width=0.65pt, rounded corners=0.8pt, top color=okgreen!16, bottom color=okgreen!3]
    (9.70, 4.10) rectangle (10.52, 4.66);
\node[font=\fontsize{6.8}{7.8}\selectfont, text=okgreen!85!black] at (10.11, 4.38) {$g_{\text{reg}}\delta\hat{V}_k$};

\draw[ink, line width=0.6pt] (10.52, 4.38) -- (10.90, 4.38);
\draw[ink, line width=0.6pt] (6.12, 2.98) -- (10.90, 2.98);
\draw[ink, line width=0.6pt, fill=white] (10.90, 4.38) circle (1.5pt);
\draw[ink, line width=0.6pt, fill=white] (10.90, 2.98) circle (1.5pt);
\node[font=\fontsize{6.6}{7.2}\selectfont] at (10.90, 4.60) {$+$};
\node[font=\fontsize{6.6}{7.2}\selectfont] at (10.90, 2.77) {$-$};
\node[font=\fontsize{7.6}{8.6}\selectfont] at (11.12, 3.68) {$V_{t,k}$};

\fill[okblue!5]  (5.78, 1.78) rectangle (11.24, 2.38);
\fill[lightbg]   (5.78, 1.18) rectangle (11.24, 1.78);
\fill[okgreen!6] (5.78, 0.58) rectangle (11.24, 1.18);

\draw[ink!75, line width=0.7pt]  (5.78, 2.38) -- (11.24, 2.38);
\draw[midgray!45, line width=0.45pt] (5.78, 1.78) -- (11.24, 1.78);
\draw[midgray!45, line width=0.45pt] (5.78, 1.18) -- (11.24, 1.18);
\draw[ink!75, line width=0.7pt]  (5.78, 0.58) -- (11.24, 0.58);

\draw[okblue, line width=1.1pt] (5.84, 2.08) -- (6.18, 2.08);
\node[anchor=west, font=\fontsize{6.3}{7.3}\selectfont] at (6.26, 2.08)
    {\textbf{Scale manifold} $\hat{\boldsymbol{\theta}}_k = [s_{\Omega,k}, (s_{\text{pol},k}), 1/\hat{Q}_k]^\top$};

\draw[ink!75, line width=1.1pt] (5.84, 1.48) -- (6.18, 1.48);
\node[anchor=west, font=\fontsize{6.3}{7.3}\selectfont] at (6.26, 1.48)
    {\textbf{States} $\hat{\mathbf{x}}_k = [z_k, U_{1,k}, U_{2,k}, V_{h,k}]^\top$; $\tilde{R}_i = s_{\text{pol}}f_{\text{BV}}R_i$};

\draw[okgreen, dashed, line width=0.75pt, fill=okgreen!12] (5.84, 0.78) rectangle (6.18, 0.98);
\node[anchor=west, font=\fontsize{6.3}{7.3}\selectfont] at (6.26, 0.88)
    {\textbf{Gated residual} $g_{\text{reg}}\delta\hat{V}_{\text{NN},k}$ ($I_k\,\delta\hat{V}_{\text{NN},k} \le 0$)};

% PANEL (c): OCV slope & LFP observability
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
    \shade[top color=okblue!7, bottom color=lightbg!40] (axis cs:20, 2.04) rectangle (axis cs:80, 4.48);
    \node[anchor=north, align=center, font=\fontsize{6.3}{7.3}\selectfont, text=midgray!90!black]
        at (axis cs:50, 4.44) {Two-phase plateau\\($V_{\text{ocv}}' < \alpha_{2p}, \alpha_q$)};

    \fill[okver!11] (axis cs:25, 3.16) rectangle (axis cs:57, 3.46);
    \fill[okver!5]  (axis cs:25, 2.93) rectangle (axis cs:57, 3.16);

    \addplot[draw=none, fill=okver!13] coordinates {""" + lfp_band_poly + r"""} -- cycle;
    \addplot[color=okblue, line width=1.0pt] coordinates {""" + data["nmc_ocv"] + r"""};
    \node[anchor=south east, font=\fontsize{7.1}{8.1}\selectfont\bfseries, text=okblue]
        at (axis cs:99, 4.21) {NMC};

    \addplot[color=okver, line width=1.0pt] coordinates {""" + data["lfp_ocv"] + r"""};
    \node[anchor=south east, font=\fontsize{7.1}{8.1}\selectfont\bfseries, text=okver]
        at (axis cs:99, 3.61) {LFP};

    \addplot[color=okver, dashed, line width=0.5pt] coordinates {""" + data["lfp_env_hi"] + r"""};
    \addplot[color=okver, dashed, line width=0.5pt] coordinates {""" + data["lfp_env_lo"] + r"""};
    \node[anchor=north, align=center, font=\fontsize{6.5}{7.5}\selectfont, text=okver] (hystlbl)
        at (axis cs:74, 2.58) {Hysteresis loop\\($\pm M_0$)};
    \draw[-{Stealth[length=1.15mm]}, line width=0.55pt, draw=okver] (hystlbl.north) -- (axis cs:74, 3.27);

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


def get_applied_energy_framework_tex():
    """Return synchronized Canonical Four-Pillar PIDKF architecture schematic for Fig. 3 (17.0 cm width)."""
    return r"""\documentclass[10pt]{article}
\usepackage[paperwidth=17.6cm,paperheight=6.4cm,margin=0.3cm]{geometry}
\pagestyle{empty}
\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb}
\usepackage{mathptmx}
\usepackage{xcolor}
\usepackage{tikz}
\usetikzlibrary{arrows.meta}

\pgfdeclarelayer{bg}
\pgfsetlayers{bg,main}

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

% 1. Lithium-Ion Cell block
\node[gblk, text width=2.04cm, minimum width=2.14cm, minimum height=1.10cm] (cell) at (1.07, 3.55)
    {\hyphenpenalty=10000\exhyphenpenalty=10000\textbf{Lithium-Ion Cell}\\{\fontsize{6.7}{7.8}\selectfont Electro-thermal \&\\aging dynamics}};

% 2. Blue group container: Pillars II & III Dual Filter
\shade[top color=okblue!9, bottom color=okblue!2, draw=okblue, line width=0.6pt, rounded corners=1.5pt]
    (4.10, 1.45) rectangle (8.18, 4.90);
\node[anchor=north west, font=\fontsize{7.2}{8.4}\selectfont\bfseries, text=okblue]
    at (4.18, 4.82) {Pillars II--III: Dual KF};

\node[bblk, text width=3.24cm, minimum height=0.92cm] (sfilt) at (6.30, 3.55)
    {\hyphenpenalty=10000\exhyphenpenalty=10000\textbf{State Filter (Secant / OU)}\\{\fontsize{6.75}{7.8}\selectfont $\hat{\mathbf{x}}_k = [z_k,\; U_{1,k},\; U_{2,k},\; V_{h,k}]^\top$}};
\node[bblk, text width=3.24cm, minimum height=0.80cm] (pfilt) at (6.30, 2.20)
    {\hyphenpenalty=10000\exhyphenpenalty=10000\textbf{Faradaic Scale Filter}\\{\fontsize{6.75}{7.8}\selectfont $\hat{\boldsymbol{\theta}}_k = [s_{\Omega,k},\; (s_{\text{pol},k}),\; 1/\hat{Q}_k]^\top$}};

\draw[{Stealth[length=1.15mm]}-{Stealth[length=1.15mm]}, line width=0.6pt, draw=okblue]
    (pfilt.north) -- (sfilt.south);

\draw[arr] (cell.east) -- (sfilt.west);
\node[anchor=south, align=center, font=\fontsize{6.8}{7.9}\selectfont]
    at (3.10, 3.64) {Measured\\$I_k,\; T_k,\; V_{t,k}$};

% 3. Dashed stage container: Pillars I & IV Voltage Predictor & Passivity
\shade[top color=okgreen!7, bottom color=lightbg!50, draw=ink!60, dashed, line width=0.55pt, rounded corners=1.5pt]
    (8.56, 1.18) rectangle (14.42, 4.90);
\node[anchor=north west, font=\fontsize{7.2}{8.4}\selectfont\bfseries, text=ink!85]
    at (8.66, 4.80) {Pillars I \& IV: Forward Physics \& Passive Residual};

\node[bblk, text width=2.48cm, minimum height=0.86cm] (phys) at (10.08, 3.55)
    {\hyphenpenalty=10000\exhyphenpenalty=10000\textbf{Pillar I Physics}\\{\fontsize{6.55}{7.6}\selectfont BV $f_{\text{BV}}$, Arrh., $k_s$, hyst.\ $\hat{V}_{\text{phys}}$}};

\node[nblk, text width=2.34cm, minimum height=0.80cm] (nn) at (10.08, 2.20)
    {\hyphenpenalty=10000\exhyphenpenalty=10000\textbf{SyncMLP (257 Params)}\\{\fontsize{6.55}{7.6}\selectfont $[6\!\to\!16\!\to\!8\!\to\!1]$ GELU}};

\node[nblk, text width=2.36cm, minimum height=0.80cm] (pass) at (12.86, 2.20)
    {\hyphenpenalty=10000\exhyphenpenalty=10000\textbf{BV Clamp \& Gate}\\{\fontsize{6.55}{7.6}\selectfont $I_k\delta\hat{V}\!\le\!0,\;\; g_{\text{reg}}(T_k,s_\Omega)$}};

\begin{pgfonlayer}{bg}
    \foreach \nd in {cell, sfilt, pfilt, phys, nn, pass} {
        \fill[ink!8, rounded corners=1.2pt]
            ([xshift=0.04cm,yshift=-0.04cm]\nd.south west) rectangle ([xshift=0.04cm,yshift=-0.04cm]\nd.north east);
    }
\end{pgfonlayer}

\draw[arr, draw=okblue] (sfilt.east) -- (phys.west);
\draw[arr, draw=okblue] (pfilt.east) -- (8.33, 2.20) -- (8.33, 3.33) -- (phys.west |- 0, 3.33);
\fill[okblue] (8.33, 2.20) circle (1.2pt);

\draw[arr, draw=okgreen] (8.33, 3.55) -- (8.48, 3.55) -- (8.48, 2.20) -- (nn.west);
\fill[okgreen] (8.33, 3.55) circle (1.2pt);

\node[anchor=center, align=center, inner sep=1pt, font=\fontsize{6.3}{7.3}\selectfont, text=ink]
    (nnin) at (11.42, 1.41) {Normalized features $\tilde{\mathbf{u}}_k = [I_k,\; T_k,\; \hat{z}_{\text{ocv},k}^-,\; \hat{U}_{1,2,k}^-,\; \hat{R}_{0,\text{rel},k}]^\top$};
\draw[-{Stealth[length=1.1mm]}, line width=0.55pt, draw=okgreen] (10.08, 1.56) -- (nn.south);
\draw[arr, draw=okgreen] (nn.east) -- (pass.west);

% 4. Summing junctions
\filldraw[fill=okblue!12, draw=ink!60, line width=0.45pt] (12.86, 3.55) circle (0.26);
\filldraw[fill=white, draw=ink, line width=0.55pt] (12.86, 3.55) circle (0.205);
\node at (12.86, 3.55) {\usebox{\sigmasym}};
\draw[arr, draw=okblue] (phys.east) -- (12.60, 3.55);
\draw[arr, draw=okgreen] (pass.north) -- (12.86, 3.29);
\node[font=\fontsize{6.8}{7.8}\selectfont] at (12.46, 3.71) {$+$};
\node[font=\fontsize{6.8}{7.8}\selectfont] at (13.02, 3.16) {$+$};

\filldraw[fill=ink!8, draw=ink!60, line width=0.45pt] (15.30, 3.55) circle (0.26);
\filldraw[fill=white, draw=ink, line width=0.55pt] (15.30, 3.55) circle (0.205);
\node at (15.30, 3.55) {\usebox{\sigmasym}};
\draw[arr] (13.12, 3.55) -- (15.04, 3.55);
\node[anchor=south, font=\fontsize{7.0}{8.0}\selectfont] at (14.08, 3.63) {$\hat{V}_{t,k}$};
\node[font=\fontsize{6.8}{7.8}\selectfont] at (14.90, 3.71) {$-$};
\node[font=\fontsize{6.8}{7.8}\selectfont] at (15.68, 3.71) {$+$};

% 5. Top BMS output rail
\draw[arr, draw=okblue] (7.78, 0 |- sfilt.north) -- (7.78, 5.34) -- (16.95, 5.34);
\node[anchor=south east, fill=okblue!10, draw=okblue!60, line width=0.5pt,
      rounded corners=1.2pt, inner xsep=3.5pt, inner ysep=1.5pt,
      font=\fontsize{7.2}{8.2}\selectfont\bfseries, text=okblue]
    at (16.92, 5.42) {$\hat{z}_k \to$ EV / BESS BMS};
\node[anchor=south west, font=\fontsize{6.3}{7.2}\selectfont, text=ink!80]
    at (7.92, 5.42) {Idle/shock gate ($|I_k|\!<\!I_{\text{th}}$ (no shock)$\Rightarrow\mathbf{K}_k\!=\!\mathbf{0}$;\; rest/shock$\Rightarrow\mathbf{K}_{\theta,k}\!=\!\mathbf{0}$)};

% 6. Asymmetric Jacobian coupling & innovation loop
\draw[arr, dashed, draw=okblue]
    (15.30, 3.29) -- (15.30, 0.86) -- (4.38, 0.86) -- (4.38, 3.42) -- (sfilt.west |- 0, 3.42);
\draw[arr, dashed, draw=okblue] (4.38, 2.20) -- (pfilt.west);
\fill[okblue] (4.38, 2.20) circle (1.2pt);
\node[anchor=center, fill=white, inner sep=2pt, font=\fontsize{6.55}{7.5}\selectfont, text=okblue]
    at (10.12, 0.86) {\textbf{Innovation $e_k = V_{t,k} - \hat{V}_{t,k}$}: State $\mathbf{C}_{x,k}$ adds gated Clarke $\lambda_J w_{\text{sp}} g_{\text{reg}}\mathbf{J}_{\text{NN}}$;\; Parameter $\mathbf{C}_{\theta,k}$ shielded via $\mathbf{C}_{x,\text{phys}}$};

% 7. Measured terminal voltage rail
\draw[arr] (cell.south) -- (1.07, 0.40) -- (15.92, 0.40) -- (15.92, 3.55) -- (15.56, 3.55);
\node[anchor=center, fill=white, inner sep=2pt, font=\fontsize{6.9}{8.0}\selectfont]
    at (8.40, 0.40) {Measured terminal voltage $V_{t,k}$};

\end{tikzpicture}
\end{document}
"""


def build_applied_energy_schematics():
    ws_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    out_dirs = [
        os.path.join(ws_root, "results"),
        os.path.join(ws_root, "submission_applied_energy"),
        os.path.join(ws_root, "submission_applied_energy", "latex_source"),
    ]
    for d in out_dirs:
        os.makedirs(d, exist_ok=True)

    data = build_pgfplots_data()
    with tempfile.TemporaryDirectory() as tmpdir:
        compile_vector_and_png(get_applied_energy_timeline_tex(), "fig1", [tmpdir] + out_dirs, dpi=600)
        compile_vector_and_png(get_applied_energy_mechanism_tex(data), "fig2", [tmpdir] + out_dirs, dpi=600)
        compile_vector_and_png(get_applied_energy_framework_tex(), "fig3", [tmpdir] + out_dirs, dpi=600)
    print("Compiled Applied Energy synchronized schematics fig1..fig3 successfully.")


if __name__ == "__main__":
    build_applied_energy_schematics()
