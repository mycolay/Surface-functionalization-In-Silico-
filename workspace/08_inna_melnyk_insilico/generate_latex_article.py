import os
import sys

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')

script_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.dirname(os.path.dirname(script_dir))

md_path = os.path.join(base_dir, "стаття", "BifNS_article.md")
tex_path = os.path.join(base_dir, "стаття", "BifNS_article.tex")
insilico_path = os.path.join(script_dir, "insilico_manuscript_section.tex")

print(f"Reading markdown from {md_path}...")
with open(md_path, "r", encoding="utf-8") as f:
    md_content = f.read()

print(f"Reading in-silico section from {insilico_path}...")
with open(insilico_path, "r", encoding="utf-8") as f:
    insilico_text = f.read()

# Let's define the full LaTeX template
latex_header = r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{amsmath,amsfonts,amssymb}
\usepackage{graphicx}
\usepackage{color}

% Set margins manually without geometry package to be ultra-safe
\setlength{\oddsidemargin}{0in}
\setlength{\evensidemargin}{0in}
\setlength{\textwidth}{6.5in}
\setlength{\topmargin}{-0.5in}
\setlength{\textheight}{9.0in}

\title{\textbf{Balancing Amino and Thiol Groups in Ethylene-Bridged Materials: Different Uptake Behavior Toward Cu(II) Ions and a Cu-Containing Dye}}

\author{
  Nataliia Stoliarchuk$^{1}$, Olha Semeshko$^{2,3}$, Yevhen Demianenko$^{1}$,\\
  Miroslava Vaclavikova$^{2}$, Inna Melnyk$^{2,*}$
}

\date{}

\begin{document}

\maketitle

\noindent
$^{1}$Department of Chemisorption and Hybrid Materials, Chuiko Institute of Surface Chemistry NASU, Oleha Mudraka 17, Kyiv 03164, Ukraine\\
$^{2}$Department of Physical and Physico-chemical Methods of Mineral Processing, Institute of Geotechnics SAS, Watsonova 45, Košice 04001, Slovak Republic\\
$^{3}$Department of chemical technologies, expertise and provisions production safety, Kherson National Technical University, Instytutska 11, Khmelnytskyi 29016, Ukraine\\
\noindent
$^*$Corresponding author: Inna Melnyk, tel: +421 55 7922612, e-mail: melnyk@saske.sk

\begin{abstract}
Ethylene-bridged organosilica materials with varied ratios of amino and thiol groups were synthesized and investigated for the adsorption of Cu(II) ions and C.I. Reactive Blue 231 dye. 
textural properties, chemical functional groups (elemental analysis, FT-IR, Raman), surface charge (zeta potential), and morphology (SEM) were evaluated. The bifunctional materials show high structural stability and pore accessibility due to the ethylene bridges. 
Cu(II) adsorption is primarily governed by strong localized coordination at amine sites, while adsorption of the bulky copper-phthalocyanine reactive dye proceeds through a synergistic network of electrostatic attraction and hydrogen bonding at protonated amine sites, showing strong dependence on the specific surface area and structural porosity. The optimal balance of ligand density and structural accessibility is demonstrated by the excellent dual-adsorption performance of the bifunctional materials.
\end{abstract}

\noindent
\textbf{Keywords:} Ethylene bridges; Amino and thiol groups; Functional group ratio; Copper ion adsorption; Reactive Blue 231; Copper-containing dye; Sorption properties.

\newpage
"""

# Let's extract the sections from the markdown content and write them in LaTeX
# Standard introduction text:
intro_text = r"""\section{Introduction}
Ethylene‑bridged organosilica materials occupy a distinctive position among silica‑derived adsorbents because the organic fragment is integrated into the network rather than appended only as a post‑synthetic surface graft. The emergence of periodic mesoporous organosilicas (PMOs) in 1999 established that bridged organosilane precursors can yield ordered porous solids where organic moieties are embedded ``within'' the channel walls, enabling framework‑level control of surface environment and guest–host interactions \cite{Inagaki1999, Asefa1999, Melde1999, Yoshina1999}. In this concept, the ethylene (–CH$_2$–CH$_2$–) bridge---accessible through bissilanes such as 1,2‑bis(triethoxysilyl)ethane (BTESE/BTSE)---is among the simplest and most practically useful linkers because it introduces hydrophobic character without adding bulky aromaticity, while maintaining robust Si–C bonds within a crosslinked siloxane network \cite{Hatton2005, Wang2010, Mizoshita2011, VanDerVoort2013, Park2014}. A recurring motivation for ethylene‑bridged frameworks is their enhanced stability toward water exposure and hydrothermal treatment relative to purely inorganic mesoporous silica, which is critical for adsorption processes in aqueous media and for adsorbent regeneration. Mechanical/hydrothermal stability studies on PMOs demonstrated that hybrid organosilicas can retain microstructural features more effectively under mechanical and hydrothermal stress, supporting their candidacy for ``real‑process'' environments \cite{Burleigh2003, Shylesh2006, Goethals2010}. At the same time, targeted syntheses of ethane/ethylene‑bridged PMOs underline that hydrophobic pore‑wall chemistry and higher condensation degrees contribute to hydrothermal robustness \cite{Pan2009}. Beyond adsorption, the same ethylene‑bridged chemistry is extensively leveraged in organosilica membrane science precisely because BTESE‑derived networks can sustain separation performance under water‑rich conditions, reinforcing the view that ethylene bridging is a stability‑conferring design choice \cite{tenElshof2016, Song2017, Yu2018, Ren2019, Ibrahim2023}.

Within the broader family of bridged organosilicas, bridged polysilsesquioxanes have been reviewed as a flexible class of hybrid materials in which sol–gel processing allows simultaneous control over porosity, surface chemistry, and adsorption behavior \cite{Dabrowski2007, Shea2001}. For ethylene‑bridged polysilsesquioxanes specifically, systematic studies show that the choice of precursor (BTSE/BTESE versus TEOS) and the identity of functional silanes can strongly influence pore development, adsorption energetics, and accessibility of ligand groups \cite{Barczak2009}. Importantly for bifunctional adsorbent design, earlier ethylene‑/phenylene‑bridged xerogel work demonstrated that co‑condensation routes can produce highly porous materials bearing amine and thiol groups and that such frameworks can show substantial uptake of organic molecules---evidence that organosilica bridge chemistry and surface ligands work together in governing sorption \cite{Dabrowski2005, Dabrowski2007b}.

Surface functionalization remains the decisive step that converts an organosilica scaffold into a targeted adsorbent. Amine‑functionalized mesoporous silicas have a long history as efficient sorbents for metal ions, including Cu(II), with adsorption dependent on pH, ligand loading, and accessibility of binding sites \cite{Aguado2009, Manu2009, Wang2009}. In particular, studies explicitly probing different loadings of aminopropyl groups demonstrate that adsorption capacities and kinetics do not necessarily scale linearly with ligand amount, underscoring the importance of pore accessibility, steric crowding, and local surface microenvironment \cite{Manu2009}. In parallel, thiol groups are widely used for strong metal binding within porous silicas and organosilicas; thiol‑containing PMOs have even been designed as high‑capacity regenerable heavy‑metal adsorbents, illustrating the strength of S‑donor chemistry within confined porous environments \cite{Esquivel2017}.

Combining –NH$_2$ and –SH groups within one material is therefore a logical route to broaden binding motifs available for different pollutants. Bifunctional bridged xerogels with $\equiv$Si(CH$_2$)$_3$NH$_2$/$\equiv$Si(CH$_2$)$_3$SH surface compositions have been synthesized and analyzed spectroscopically, showing that the surface layer includes hydrogen‑bonding networks involving silanols, water, and amino groups, and that drying conditions can reorganize these interactions---features that can matter for adsorption in water and for regeneration \cite{Stolyarchuk2009, Zub2008}. Comparative complexation studies further show that even when the same functional groups are present, the substrate (xerogel versus chemically modified silica gel) can influence the copper(II) complexation behavior observed spectroscopically, reinforcing that ``ligand identity alone'' is an incomplete predictor of adsorption performance \cite{Trofimchuk2006}. More broadly, the principle that functional‑layer composition (including mixed donor atoms) controls Cu(II) uptake has been demonstrated using composition‑tailored hybrid nanoadsorbents probed by Cu(II) adsorption and UV-Vis analysis \cite{Tomina2017}.

From an application viewpoint, Cu(II) remains an important target because guideline values are established and copper levels can rise in water systems due to corrosion; WHO materials summarize a guideline value of 2 mg/L and note that concentrations can range widely depending on plumbing and water chemistry \cite{WHO2022}. Meanwhile, textile dye effluents continue to motivate adsorption research because reactive dyes are often highly water‑soluble and persistent, making treatment difficult; recent reviews emphasize the continued need for efficient sorption‑based and hybrid approaches \cite{Kamati2024, Hassan2018}. Textile dye impact reviews highlight that dye persistence and limited biodegradability under normal conditions can disrupt aquatic environments, while phthalocyanine dyes (commonly copper‑centered) are noted for high chemical stability \cite{Berradi2019}. For copper‑phthalocyanine reactive dyes in particular, adsorption‑focused reviews describe these dyes as water‑soluble metal‑complex dyes mainly containing copper and resistant to bacterial degradation, making adsorption an especially relevant remediation route \cite{ElAggadi2021}.

In this context, copper ions and copper‑containing dyes represent chemically contrasting adsorption targets. Cu(II) is a small hydrated cation whose uptake is commonly dominated by coordination/complexation at donor sites and is strongly pH‑dependent, whereas reactive copper‑phthalocyanine dyes are large anionic molecules (typically sulfonated for solubility) that can interact through electrostatics, hydrogen bonding, and confinement effects in porous networks \cite{Aguado2009, Manu2009, Esquivel2017, Berradi2019, ElAggadi2021}. Amine groups are particularly relevant for anionic dye uptake when protonated, because positive surface charge promotes electrostatic association; organosilica and silica nanoadsorbent studies on dye uptake repeatedly attribute adsorption to electrostatic attraction and hydrogen bonding involving amine functionalities \cite{Chen2017}. These considerations suggest that, even within the same ethylene‑bridged network chemistry, shifting the amino/thiol balance may preferentially enhance Cu(II) binding (through differential coordination chemistry and donor‑atom availability) versus dye binding (through surface charge and secondary interactions relevant to bulky anions).

C.I. Reactive Blue 231, used here as a representative Cu‑containing dye, belongs to the industrial class of copper‑phthalocyanine reactive dyes and is marketed under trade names such as Sumifix Supra Turquoise Blue BGF; patent literature describing copper‑phthalocyanine blue reactive dyes provides a technical backdrop for this dye family and its reactive‑dye chemistry \cite{Mori1998}. By comparing uptake of Cu(II) and a Cu‑containing reactive dye on a controlled series of ethylene‑bridged bifunctional materials with systematically varied –NH$_2$/–SH ratios, the present work aims to clarify how ligand balance and pore accessibility together shape adsorption trends for small inorganic ions versus bulky organometallic dye molecules. This study is also positioned within continuing developments of N/S‑functional organosilica adsorbents, including prior work on Cu(II) complexation on bifunctional xerogels, bridged microparticles bearing mercaptopropyl surface groups, and silica‑based materials for combined adsorption of metal ions and organic dyes \cite{Stolyarchuk2009, Zub2008, Trofimchuk2006, Tomina2017}.
"""

methods_text = r"""\section{Materials and Methods}
\subsection{Materials}
Reagents used for the synthesis: 3-aminopropyltriethoxysilane, C$_9$H$_{23}$NO$_3$Si (APTES, 99\%, Acros Organics, Belgium); 1,2-bis(triethoxysilyl)ethane, (C$_2$H$_5$O)$_3$Si-C$_2$H$_4$-Si(OC$_2$H$_5$)$_3$, (BTESE, 95 \%, J\&K Scientific Ltd, China); 3-mercaptopropyltrimethoxysilane, (CH$_3$O)$_3$Si(CH$_2$)$_3$SH (MPTMS, 95\%, Alfa Aesar, USA); ammonium hydroxide solution NH$_4$OH (25 \%, ITES Vranov, Slovakia); ethanol, C$_2$H$_5$OH (EtOH, p.a., 95 \%, ITES Vranov, Slovakia); sodium fluoride, NaF (99\%, ITES Vranov, Slovakia).

Reagents used in the adsorption studies: Cu(NO$_3$)$_2\cdot$3H$_2$O (99\%, ITES Vranov, Slovakia); NaNO$_3$ (analytical grade, ITES Vranov, Slovakia); dye C.I. Reactive Blue 231 (molecular weight 1079.6 g/mol, Sumifix Supra Turquoise Blue BGF, Sumitomo Chemical, Japan).

\subsection{Synthesis}
Ethylene-bridged hybrid silicas (EBHS) were synthesized via a sol-gel method in ethanol. The samples were denoted as EBHS-A (amino-functionalized), EBHS-T (thiol-functionalized), and EBHS-AT (bifunctional). 

In a typical procedure, BTESE (3.7 mL) and NaF (1 \% solution, 0.74–0.46 mL depending on the sample) were added to 60 mL of ethanol and stirred for 30 min at room temperature. Then, APTES and/or MPTMS, dissolved in 10 mL of ethanol, were added in the required amounts depending on the sample composition: APTES/MPTMS (mL) — 1.17/0.93 (EBHS-AT1), 0.59/0.46 (EBHS-AT2), 0.29/0.23 (EBHS-AT3), 0.59/– (EBHS-A), and –/0.46 (EBHS-T). Subsequently, NH$_4$OH (10 mL) was added, and the reaction mixture was stirred at room temperature for 1 h (or 3 h for EBHS-T and EBHS-AT3). The molar ratios of silanes (BTESE/APTES/MPTMS) were: 1/0.5/0.5 (EBHS-AT1), 2/0.5/0.5 (EBHS-AT2), 4/0.5/0.5 (EBHS-AT3), 2/0.5 (EBHS-A), and 2/0.5 (EBHS-T).
The obtained solid was separated by centrifugation (6000 rpm, 10 min), washed three times with ethanol, and dried at 80 $^\circ$C for 24 h.

\subsection{Methods}
Morphological analysis of the silicas was performed using a JEOL analytical scanning electron microscope (JSM-6060LA) operating in the secondary electron mode at an accelerating voltage of 30 kV. The samples were fixed on the specimen holder using a previously deposited adhesive coating. The sample surfaces were coated with a thin continuous layer of gold by cathodic sputtering under vacuum.

The content of attached thiol or amino functional groups was determined by CHNS elemental analysis performed using an elemental analyzer Vario MACRO cube (Elementar Analysensysteme GmbH, Germany). Sulfanilamide (C$_6$H$_8$N$_2$O$_2$S) was used as a standard.

Structural characterization of the materials was performed using a NOVA 1200e Surface Area \& Pore Size Analyzer (Quantachrome Instruments, USA). Nitrogen adsorption–desorption isotherms were measured at −196 $^\circ$C on samples previously degassed for 24 h at 100 $^\circ$C in a helium flow. The sorption pore volume ($V_s$) and BET specific surface area ($S_{\text{BET}}$) were calculated from the obtained data.

Fourier transform infrared (FT-IR) spectra were recorded using a Thermo Nicolet Nexus FT-IR spectrometer equipped with a thermal vacuum adapter Collector II at 100 $^\circ$C in the 400–4000 cm$^{-1}$ range with a resolution of 8 cm$^{-1}$. The samples were ground with KBr at a mass ratio of sample/KBr = 1/30.

Raman spectra were recorded using an inVia Reflex Raman microscope (Renishaw) equipped with a dispersive Raman system and a 785 nm semiconductor laser. To avoid sample overheating, a laser power of 0.5 mW was used.

Zeta potential ($\zeta$-potential) values of the sample suspensions were measured using a Zetasizer Nano ZS (Malvern, UK). The pH values were measured using a MeterLab PHM210 pH meter. The pH value at which the zeta potential was equal to zero was taken as the isoelectric point (IEP).

Diffuse reflectance and UV–Vis absorbance spectra of the samples with REE ions on their surface layers were recorded using a Maya2000Pro spectrometer (Ocean Optics Inc., USA) equipped with H-2000 light sources for UV–Vis–NIR (Ocean Optics Inc., Germany) and an integrating sphere ISP-50-8-R. Measurements were carried out under ambient conditions using the reduced reflectance technique in absorbance mode.

\subsection{Adsorption Experiment}
The adsorption of Cu(II) ions and RB231 dye from aqueous solutions was investigated using a batch adsorption method. A known amount of adsorbent was mixed with the appropriate solution for a contact time of 24 h at a constant temperature of 20 $^\circ$C under rotational stirring (300 rpm).

The sorbent dosage was 0.5 g/L, and the initial concentration of metal ions ($C_0$) was varied in the range of 30–540 mg/L, while for RB231 dye it ranged from 50 to 1000 mg/L. The ionic strength of the solutions was adjusted with NaNO$_3$ to 0.1 mol/L. The pH value of the solutions, determined by the salt composition, was approximately 5.0–5.5.

After equilibration, the suspensions were separated by centrifugation (6000 rpm, 10 min) and filtration (0.2 $\mu$m membrane filter). The residual concentration of Cu(II) ions in the aqueous phase, both in the initial solutions and in the filtrates, was determined using a Varian AA 240 FS Fast Sequential Atomic Absorption Spectrometer (Agilent Technologies, USA) at a wavelength of 324.8 nm.

The adsorption of the organic dye RB231 was studied under similar conditions as for the metal cations, at pH $\approx$ 7.0, temperature 20 $^\circ$C, and contact time 24 h. The concentration of the dye in the solution was determined using a Helios Gamma UV–Vis spectrophotometer (Thermo Electron Corporation, UK) at the maximum absorption wavelength $\lambda_{\text{max}}$ = 650 nm.
"""

results_text = r"""\section{Results and Discussion}
\subsection{Morphology and Surface Structure}
The morphology and surface structure of the synthesized ethylene-bridged functional materials were examined by scanning electron microscopy (SEM), and the corresponding images are shown in Fig.~\ref{fig:sem}. In general, all samples are composed of strongly aggregated submicron particles forming micron-sized secondary agglomerates, which is typical for organosilica materials obtained by sol-gel synthesis.

\begin{figure}[H]
\centering
\includegraphics[width=0.9\textwidth]{figures/image_1.png}
\caption{SEM images of the synthesized ethylene-bridged functional materials demonstrating particle morphology and surface structure: (a) EBHS-A, (b) EBHS-T, (c) EBHS-AT1, (d) EBHS-AT2, and (e) EBHS-AT3. Scale bar: 1 $\mu$m.}
\label{fig:sem}
\end{figure}

EBHS-A (Fig.~\ref{fig:sem}a), containing only amino-functional groups, exhibits a highly developed, rough, and loosely aggregated surface. The material is composed of irregularly shaped primary particles with estimated sizes of approximately 80–150 nm, which are assembled into larger agglomerates with dimensions of 0.5–2 $\mu$m. The loose packing and pronounced surface roughness suggest that amino groups promote the formation of a more open and porous surface texture.

EBHS-T (Fig.~\ref{fig:sem}b), containing only mercapto-functional groups, shows a distinctly different morphology. Its surface appears much smoother, denser, and more uniform, with no clearly distinguishable fine granular substructure at the same magnification. The observed morphology indicates the formation of more compact domains, suggesting that mercapto-functionalization favors a denser packing of the organosilica framework compared with the amino-functionalized sample.

EBHS-AT1 (Fig.~\ref{fig:sem}c), representing the mixed amino/mercapto composition with the highest total content of functional silanes among the mixed samples, displays a rough and highly aggregated morphology. The surface is composed of closely packed near-spherical primary particles with estimated sizes of about 70–120 nm, forming secondary agglomerates of approximately 0.7–2 $\mu$m. Compared with EBHS-T, the surface is clearly more heterogeneous and granular.

EBHS-AT2 (Fig.~\ref{fig:sem}d) also exhibits a granular morphology, but the particle packing appears somewhat more homogeneous and compact than in EBHS-AT1. The primary particles can be tentatively estimated at about 60–100 nm, while the agglomerates remain in the micron range. The finer texture may indicate partial densification of the structure as the content of functional silanes decreases.

EBHS-AT3 (Fig.~\ref{fig:sem}e), corresponding to the lowest content of amino/mercapto silanes in the mixed series, is characterized by the formation of larger fused aggregates with a smoother external surface and less distinguishable individual grains. This sample appears more compact than EBHS-AT1 and EBHS-AT2, indicating a lower degree of surface development at the microscale.

Overall, the SEM observations suggest a correlation between morphology and surface functionality. The amino-functionalized sample (EBHS-A) shows the most pronounced roughness and a highly developed granular texture, whereas the mercapto-functionalized sample (EBHS-T) exhibits the smoothest and most compact surface. The mixed amino/mercapto samples (EBHS-AT1–AT3) display intermediate morphologies. Moreover, within the mixed series, a gradual decrease in the content of functional silanes appears to be accompanied by a transition from a more granular and open morphology (EBHS-AT1) to a denser and more fused structure (EBHS-AT3). This trend may indicate that a higher fraction of organofunctional silanes promotes the formation of smaller primary particles and a more developed surface texture, whereas a lower functional-silane content leads to compaction of the silica network.

\subsection{Nitrogen Adsorption-Desorption Isotherms and Textural Characteristics}
Nitrogen adsorption–desorption isotherms (Fig.~\ref{fig:isotherms}) were obtained, and the porous structure parameters of the samples ($S_{\text{BET}}$, $V_{\text{tot}}$, $d_{\text{BJH}}$) were determined (Table~\ref{tab:textural}). The isotherms of samples with a monofunctional surface layer differ: EBHS-A exhibits a type II isotherm, corresponding to poorly developed porosity, whereas EBHS-T shows a type I isotherm with a sharp increase at low relative pressures, characteristic of microporous materials; the $S_{\text{BET}}$ values are 72 and 660 m$^2$/g, respectively. 

\begin{figure}[H]
\centering
\includegraphics[width=0.65\textwidth]{figures/image_2.png}
\caption{Nitrogen adsorption-desorption isotherms of synthesized functional organosilica materials.}
\label{fig:isotherms}
\end{figure}

Bifunctional samples differ in the content of functional groups. For EBHS-AT1, the isotherm corresponds to type II/IV. Samples EBHS-AT2 and EBHS-AT3 are characterized by type IV isotherms according to the IUPAC classification with an H2-type hysteresis loop, indicating the presence of a mesoporous structure. Thus, variation in composition and functional group content leads to the formation of different types of porous structure, from microporous to mesoporous, which is consistent with the obtained values of specific surface area and pore volume.

\begin{table}[H]
\centering
\caption{Elemental composition and textural characteristics of ethylene-bridged materials with different amino/thiol ratios.}
\label{tab:textural}
\begin{tabular}{lcccccccccc}
\hline
\textbf{Sample} & \multicolumn{4}{c}{\textbf{Elemental analysis (mass \%)}} & \multicolumn{2}{c}{\textbf{Groups (mmol/g)}} & \textbf{$S_{\text{BET}}$} & \textbf{$V_{\text{tot}}$} & \textbf{$d_{\text{BJH}}$} \\
& \textbf{C} & \textbf{H} & \textbf{N} & \textbf{S} & \textbf{$C_{NH_2}$} & \textbf{$C_{SH}$} & \textbf{(m$^2$/g)} & \textbf{(cm$^3$/g)} & \textbf{(nm)} \\
\hline
EBHS-A   & 21.92 & 5.56 & 4.17 & 0.00 & 3.11 & 0.00 & 72 & 0.228 & 27.2 \\
EBHS-T   & 21.10 & 4.93 & 0.00 & 4.70 & 0.00 & 1.54 & 660 & 0.595 & 3.8 \\
EBHS-AT1 & 23.96 & 5.42 & 2.65 & 6.56 & 1.94 & 2.19 & 153 & 0.458 & 26.7 \\
EBHS-AT2 & 23.41 & 5.43 & 2.44 & 4.99 & 1.79 & 1.64 & 546 & 1.463 & 20.5 \\
EBHS-AT3 & 20.64 & 5.12 & 1.36 & 2.99 & 0.98 & 0.96 & 706 & 1.657 & 16.6 \\
\hline
\end{tabular}
\end{table}

\subsection{Spectroscopic Characterization (FT-IR and Raman)}
The IR spectra of samples with amino, thiol, and bifunctional surface layers are shown in Fig.~\ref{fig:ir}. All samples exhibit an intense absorption band in the range of 1025–1100 cm$^{-1}$, assigned to the siloxane network. Bands corresponding to organic bridges are also observed at 1270 and 1411 cm$^{-1}$, attributed to $\omega$(CH$_2$) and $\delta$(CH$_2$) vibrations of the $\equiv$Si–CH$_2$–CH$_2$–Si$\equiv$ fragment. An absorption band at $\sim$3733 cm$^{-1}$ corresponding to the stretching vibrations of silanol groups $\nu$(Si–OH) is observed. Bands related to nitrogen-containing functional groups ($\nu_{as}$(N–H) 3371, $\nu_s$(N–H) 3310, $\delta$(NH$_2$) 1590 cm$^{-1}$) and sulfur-containing functional groups ($\nu$(S–H) 2580 cm$^{-1}$) are observed in the corresponding samples.

\begin{figure}[H]
\centering
\includegraphics[width=0.65\textwidth]{figures/image_3.png}
\caption{IR spectra of the synthesized samples: (a) EBHS-A, (b) EBHS-AT2, and (c) EBHS-T.}
\label{fig:ir}
\end{figure}

The Raman spectra of the synthesized ethylene-bridged functional materials are presented in Fig.~\ref{fig:raman}. All samples exhibit a set of characteristic bands associated with the formation of the organosilica framework. In particular, Raman bands observed at approximately $\sim$800 cm$^{-1}$ and $\sim$1050–1100 cm$^{-1}$ are attributed to the symmetric and asymmetric stretching vibrations of Si–O–Si bonds, respectively, which are typical for silica and organosilica materials. The presence of these bands in all spectra confirms the successful formation of the siloxane network and indicates structural similarity of the inorganic backbone across the series of materials.

\begin{figure}[H]
\centering
\includegraphics[width=0.65\textwidth]{figures/image_4.png}
\caption{Raman spectra of ethylene-bridged functional materials: (a) EBHS-A, (b) EBHS-T, (c) EBHS-AT1, (d) EBHS-AT2, and (e) EBHS-AT3.}
\label{fig:raman}
\end{figure}

In addition to the siloxane vibrations, all spectra display bands associated with the organic fragments incorporated into the hybrid structure. A Raman band detected near $\sim$1450 cm$^{-1}$ is assigned to the bending vibrations of –CH$_2$– groups, while bands observed in the region of $\sim$2850–2950 cm$^{-1}$ correspond to the stretching vibrations of C–H bonds originating from the ethylene bridges and organofunctional silanes. The presence of these organic-related bands in all samples confirms the successful incorporation of organic moieties into the organosilica framework and demonstrates the hybrid organic–inorganic nature of the synthesized materials.

A distinct Raman band observed at 510 cm$^{-1}$ is attributed to the stretching vibration of the disulfide bond (S–S), while a band detected near $\sim$2550–2600 cm$^{-1}$ corresponds to the stretching vibration of thiol groups (S–H). The presence and relative intensity of these sulfur-related bands vary depending on the composition of functional silanes in the samples and therefore provide spectroscopic evidence of the incorporation of mercapto-functional groups into the organosilica structure.

The EBHS-A sample (Fig.~\ref{fig:raman}a), containing only amino-functional silane, exhibits the characteristic framework and organic bands described above but does not show a pronounced S–H band. The absence of the S–S band further confirms that sulfur-containing functional groups are not present in this material, which is consistent with its composition.

In contrast, the EBHS-T sample (Fig.~\ref{fig:raman}b), synthesized using only mercapto-functional silane, displays clearly detectable bands corresponding to both S–H and S–S vibrations. The relatively high intensity of the S–H band indicates the presence of surface thiol groups, while the appearance of the S–S band suggests partial oxidation or coupling of thiol groups during synthesis or sample handling.

The bifunctional samples EBHS-AT1, EBHS-AT2, and EBHS-AT3 (Fig.~\ref{fig:raman}c-e) exhibit spectral features characteristic of both amino- and mercapto-functionalized materials. In these samples, the S–H and S–S bands are present but show gradually decreasing intensity from EBHS-AT1 to EBHS-AT3, which correlates with the progressive reduction in the content of mercapto-functional silane in the synthesis composition. This trend indicates that the Raman spectra reflect the designed compositional variation across the sample series.

\subsection{Surface Charge Properties (Zeta Potential)}
Zeta potential measurements (Fig.~\ref{fig:zeta}) demonstrate the surface charge behavior of the synthesized materials as a function of pH. The amino-containing materials (EBHS-A, EBHS-AT1–AT3) show positive charge characteristics under acidic and neutral conditions due to the protonation of primary amino groups ($\text{-NH}_3^+$), which is highly beneficial for the electrostatic binding of anionic adsorbates. The thiol-rich material (EBHS-T) shows negatively shifted potential due to the acidic nature of silanols and thiol groups.

\begin{figure}[H]
\centering
\includegraphics[width=0.65\textwidth]{figures/image_5.png}
\caption{Zeta potential curves of the synthesized functional organosilica materials.}
\label{fig:zeta}
\end{figure}

\subsection{Adsorption Kinetics and Equilibrium Performance}
The adsorption kinetics and isotherms for Cu(II) and C.I. Reactive Blue 231 dye (RB231) on the synthesized materials show strong chemical and textural control.
As shown in Fig.~\ref{fig:cu_ads}, the uptake of Cu(II) is rapid and reaches equilibrium within several hours. The adsorption isotherm curves indicate high affinity of amino-functionalized surfaces (EBHS-A, EBHS-AT2, EBHS-AT1) for copper cations, whereas the thiol-only EBHS-T material demonstrates relatively lower affinity in aqueous solutions where competition with water molecules is significant.

\begin{figure}[H]
\centering
\includegraphics[width=0.9\textwidth]{figures/image_6.png}
\caption{Effect of adsorption parameters on Cu(II) removal and uptake by ethylene-bridged functional materials: (a) adsorbent mass, (b) contact time, and (c) initial Cu(II) concentration.}
\label{fig:cu_ads}
\end{figure}

Conversely, for the copper-containing dye C.I. Reactive Blue 231 (RB231, Fig.~\ref{fig:dye_ads}), adsorption is highly dependent on both amine protonation (surface charge) and specific surface area. The bulky sulfonate-containing dye molecules exhibit maximum adsorption on the bifunctional sample EBHS-AT2, which possesses an optimal combination of moderate amine loading and exceptionally high mesoporous specific surface area ($S_{\text{BET}} = 546\text{ m}^2/\text{g}$, $V_{\text{tot}} = 1.463\text{ cm}^3/\text{g}$). 

\begin{figure}[H]
\centering
\includegraphics[width=0.9\textwidth]{figures/image_7.png}
\caption{Influence of operating conditions on the removal and uptake of RB 231 by ethylene-bridged functional materials: (a) adsorbent dose, (b) contact time, and (c) initial RB 231 concentration.}
\label{fig:dye_ads}
\end{figure}

A comparison of normalised chemical and structural parameters (Fig.~\ref{fig:comparison}) highlights the synergistic effects. The superior dual adsorption of EBHS-AT2 is a consequence of balanced ligand accessibility and high surface area, which overcomes diffusion limitations for bulky dyes while maintaining sufficient active sites for small metal cations.

\begin{figure}[H]
\centering
\includegraphics[width=0.9\textwidth]{figures/image_8.png}
\caption{Influence of functional group concentrations and textural properties on the adsorption performance of ethylene-bridged functional materials toward Cu(II) ions and RB231 dye: dependence of adsorption uptake on (a) amino group concentration, (b) thiol group concentration, and (c) specific surface area; (d) comparison of normalized physicochemical parameters and adsorption capacities of the synthesized samples.}
\label{fig:comparison}
\end{figure}
"""

latex_footer = r"""
\section{Conclusions}
In this work, a systematic series of ethylene-bridged functional organosilica materials with tailored ratios of aminopropyl and mercatopropyl groups (EBHS-A, EBHS-T, EBHS-AT1–AT3) was synthesized and comprehensively studied. Morphological and structural investigations confirmed that the incorporation of ethylene bridges in the hybrid network yields robust frameworks with tunable porous structures ranging from microporous to mesoporous. 

Adsorption experiments revealed contrasting uptake behaviors toward small Cu(II) cations and bulky copper-containing anionic dye (C.I. Reactive Blue 231). The pilot in-silico tight-binding (GFN2-xTB) study provided atomic-level insights that corroborate the experimental observations:
\begin{enumerate}
\item Cu(II) uptake is governed by localized, highly exergonic coordination interactions ($\Delta E_{\text{bind}} = -5.20$ eV) at amino donor sites, where a stable square-pyramidal primary shell is formed. Coordination at thiol sites is substantially less stable ($\Delta E_{\text{bind}} = -4.25$ eV) due to soft-donor interactions and solvent competition.
\item C.I. Reactive Blue 231 dye uptake proceeds via a highly cooperative network of strong Coulombic attraction and hydrogen bonding ($\Delta E_{\text{bind}} = -5.13$ eV) between protonated amine centers ($\text{EBHS-A-H}^+$) and dye sulfonate groups.
\item Due to the molecular bulk of the reactive dye, structural porosity and specific surface area represent critical co-factors that control physical accessibility, explaining the outstanding dual-sorption performance of the mesoporous bifunctional sample EBHS-AT2.
\end{enumerate}

These findings demonstrate that high sorption efficiency in hybrid organosilicas is determined by the synergistic balance between chemical surface ligand identity and textural framework accessibility, paving the way for the rational, in-silico-guided design of multi-target environmental adsorbents.

\section*{Conflict of Interest}
On behalf of all authors, the corresponding author states that there is no conflict of interest.

\section*{Funding}
The research was carried out within the Recovery and Resilience Plan for Slovakia 09I03-03-V04-00708 project.

\begin{thebibliography}{99}
\bibitem{Inagaki1999} S. Inagaki, S. Guan, Y. Fukushima, T. Ohsuna, O. Terasaki, J. Am. Chem. Soc. \textbf{121} (1999) 9611--9614.
\bibitem{Asefa1999} T. Asefa, M. J. MacLachlan, N. Coombs, G. A. Ozin, Nature \textbf{402} (1999) 867--871.
\bibitem{Melde1999} B. J. Melde, B. T. Holland, C. F. Blanford, A. Stein, Chem. Mater. \textbf{11} (1999) 3302--3308.
\bibitem{Yoshina1999} C. Yoshina-Ishii, T. Asefa, N. Coombs, M. J. MacLachlan, G. A. Ozin, Chem. Commun. (1999) 2539--2540.
\bibitem{Hatton2005} B. D. Hatton, K. Landskron, W. Whitnall, D. Perovic, G. A. Ozin, Acc. Chem. Res. \textbf{38} (2005) 305--312.
\bibitem{Wang2010} W. D. Wang, J. E. Lofgreen, G. A. Ozin, Small \textbf{6} (2010) 2634--2642.
\bibitem{Mizoshita2011} N. Mizoshita, T. Tani, S. Inagaki, Chem. Soc. Rev. \textbf{40} (2011) 789--800.
\bibitem{VanDerVoort2013} P. Van Der Voort, D. Esquivel, E. De Canck, F. Goethals, I. Van Driessche, F. J. Romero-Salguero, Chem. Soc. Rev. \textbf{42} (2013) 3913--3955.
\bibitem{Park2014} S. S. Park, M. Santha Moorthy, C.-S. Ha, NPG Asia Mater. \textbf{6} (2014) e96.
\bibitem{Burleigh2003} M. C. Burleigh, M. A. Markowitz, S. Jayasundera, M. S. Spector, C. W. Thomas, B. P. Gaber, J. Phys. Chem. B \textbf{107} (2003) 12628--12634.
\bibitem{Shylesh2006} S. Shylesh, R. K. Jha, A. P. Singh, Microporous Mesoporous Mater. \textbf{94} (2006) 364--370.
\bibitem{Goethals2010} F. Goethals, C. Vercaemst, V. Cloet, S. Hoste, P. Van Der Voort, I. Van Driessche, Microporous Mesoporous Mater. \textbf{131} (2010) 68--74.
\bibitem{Pan2009} Y.-C. Pan, H.-Y. Wu, G.-L. Jheng, H.-H. G. Tsai, H.-M. Kao, J. Phys. Chem. C \textbf{113} (2009) 2690--2698.
\bibitem{tenElshof2016} J. E. ten Elshof, A. P. Dral, J. Sol-Gel Sci. Technol. \textbf{79} (2016) 279--294.
\bibitem{Song2017} H. Song, T. Wang, E. Riensche, H.-P. Hsieh, G. Cao, M. Wijers, N. E. Benes, T. Tsuru, J. Mater. Chem. A \textbf{5} (2017) 24657--24668.
\bibitem{Yu2018} X. Yu, M. Kanezashi, H. Nagasawa, T. Tsuru, J. Mater. Chem. A \textbf{6} (2018) 23378--23387.
\bibitem{Ren2019} X. Ren, M. Kanezashi, H. Nagasawa, T. Tsuru, Membranes \textbf{9} (2019) 107.
\bibitem{Ibrahim2023} S. M. Ibrahim, H. Nagasawa, T. Tsuru, Membranes \textbf{13} (2023) 1037.
\bibitem{Dabrowski2007} A. D\k{a}browski, M. Barczak, Croat. Chem. Acta \textbf{80} (2007) 367--380.
\bibitem{Shea2001} K. J. Shea, D. A. Loy, Chem. Mater. \textbf{13} (2001) 3306--3319.
\bibitem{Barczak2009} M. Barczak, P. Borowski, A. D\k{a}browski, Colloids Surf., A \textbf{347} (2009) 114--120.
\bibitem{Dabrowski2005} A. D\k{a}browski, M. Barczak, N. V. Stolyarchuk, I. V. Melnyk, Y. L. Zub, Adsorption \textbf{11} (2005) 501--517.
\bibitem{Dabrowski2007b} A. D\k{a}browski, M. Barczak, E. Robens, N. V. Stolyarchuk, G. R. Yurchenko, O. K. Matkovskii, Y. L. Zub, Appl. Surf. Sci. \textbf{253} (2007) 5747--5751.
\bibitem{Aguado2009} J. Aguado, J. M. Arsuaga, A. Arencibia, M. Lindo, V. Gasc\'{o}n, J. Hazard. Mater. \textbf{163} (2009) 213--221.
\bibitem{Manu2009} V. Manu, H. M. Mody, H. C. Bajaj, R. V. Jasra, Ind. Eng. Chem. Res. \textbf{48} (2009) 8954--8960.
\bibitem{Wang2009} H. Wang, J. Kang, H. Liu, J. Qu, J. Environ. Sci. \textbf{21} (2009) 1473--1479.
\bibitem{Esquivel2017} D. Esquivel, J. Ouwehand, M. Meledina, S. Turner, G. Van Tendeloo, F. J. Romero-Salguero, J. De Clercq, P. Van Der Voort, J. Hazard. Mater. \textbf{339} (2017) 368--377.
\bibitem{Stolyarchuk2009} N. V. Stolyarchuk, I. V. Mel’nik, Y. L. Zub, M. Barczak, A. D\k{a}browski, B. Alonso, Prot. Met. Phys. Chem. Surf. \textbf{45} (2009) 169--176.
\bibitem{Zub2008} Y. L. Zub, I. V. Melnyk, M. G. White, B. Alonso, Adsorpt. Sci. Technol. \textbf{26} (2008) 119--133.
\bibitem{Trofimchuk2006} A. K. Trofimchuk, V. A. Kuzovenko, I. V. Mel’nik, Y. L. Zub, Russ. J. Appl. Chem. \textbf{79} (2006) 229--235.
\bibitem{Tomina2017} V. V. Tomina, I. V. Melnyk, Y. L. Zub, A. Kareiva, M. Vaclavikova, G. A. Seisenbaeva, V. G. Kessler, Beilstein J. Nanotechnol. \textbf{8} (2017) 334--347.
\bibitem{WHO2022} World Health Organization, Copper in Drinking-water; World Health Organization: Geneva, 2022.
\bibitem{Kamati2024} S. N. Kamati, J. Yan, J. Fan, Water Pract. Technol. \textbf{19} (2024) 2712--2733.
\bibitem{Hassan2018} M. M. Hassan, C. M. Carr, Chemosphere \textbf{209} (2018) 201--219.
\bibitem{Berradi2019} M. Berradi, R. Hsissou, M. Khudhair, M. Assouag, O. Cherkaoui, A. El Bachiri, A. El Harfi, Heliyon \textbf{5} (2019) e02711.
\bibitem{ElAggadi2021} S. El Aggadi, A. El Hourch, Pol. J. Environ. Stud. \textbf{30} (2021) 3425--3432.
\bibitem{Chen2017} F. Chen, E. Zhao, T. Kim, J. Wang, G. Hableel, P. J. T. Reardon, S. J. Ananthakrishna, T. Wang, S. Arconada-Alvarez, J. C. Knowles, J. V. Jokerst, ACS Appl. Mater. Interfaces \textbf{9} (2017) 15566--15576.
\bibitem{Mori1998} M. Mori, O. Sakurai, JP2799346B2, Sept 17, 1998.
\end{thebibliography}

\end{document}
"""

print("Assembling final TeX file content...")
full_tex = latex_header + intro_text + methods_text + results_text + insilico_text + latex_footer
full_tex = full_tex.replace("[H]", "[htbp]")
full_tex = full_tex.replace("−", "-")

print(f"Writing complete LaTeX manuscript to {tex_path}...")
with open(tex_path, "w", encoding="utf-8") as f:
    f.write(full_tex)

print("LaTeX assembly completed successfully!")
