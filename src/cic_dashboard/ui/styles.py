"""Small, shared visual refinements for Streamlit's native components."""

import streamlit as st


def apply() -> None:
    """Set a readable page rhythm and consistent focus and control states."""
    st.markdown(
        """
        <style>
        /* The top padding has to clear Streamlit's fixed header (3.75rem): without it the
           first block slides under the navigation bar. */
        [data-testid="stMainBlockContainer"] {
            max-width: 1440px;
            padding: calc(3.75rem + clamp(1rem, 3vh, 2rem)) clamp(1rem, 3vw, 2.5rem) 4rem;
        }

        [data-testid="stHeadingWithActionElements"] h1 {
            font-size: clamp(2.25rem, 4vw, 3.25rem);
            font-weight: 720;
            letter-spacing: -0.035em;
            line-height: 1.08;
            margin-bottom: 0.55rem;
        }

        [data-testid="stHeadingWithActionElements"] h2 {
            font-size: clamp(1.45rem, 2vw, 1.75rem);
            font-weight: 680;
            letter-spacing: -0.02em;
            margin-top: 2.25rem;
            margin-bottom: 0.65rem;
        }

        [data-testid="stMarkdownContainer"] > p {
            max-width: 78ch;
            line-height: 1.58;
        }

        [data-testid="stMetric"] {
            border-radius: 0.8rem;
        }

        [data-testid="stMetricLabel"] {
            font-weight: 600;
        }

        [data-testid="stBaseButton-primary"],
        [data-testid="stBaseButton-secondary"] {
            border-radius: 0.65rem;
            font-weight: 620;
            transition: background-color 140ms ease, border-color 140ms ease;
        }

        [data-testid="stTextInputRootElement"] input,
        [data-testid="stTextAreaRootElement"] textarea {
            border-radius: 0.65rem;
        }

        button:focus-visible,
        a:focus-visible,
        input:focus-visible,
        textarea:focus-visible,
        [role="combobox"]:focus-visible,
        [role="tab"]:focus-visible {
            outline: 3px solid #C54B53 !important;
            outline-offset: 3px;
        }

        .st-key-cic-home-hero {
            background: color-mix(in srgb, #C54B53 8%, transparent);
            border: 1px solid rgba(197, 75, 83, 0.32);
            border-left: 4px solid #C54B53;
            border-radius: 0.9rem;
            margin: 0.25rem 0 1.4rem;
            padding: clamp(1rem, 2.8vw, 1.8rem);
        }

        .st-key-cic-home-hero [data-testid="stHeadingWithActionElements"] h1 {
            margin-top: 0;
        }

        /* Home "start here" cards: the whole card is the link target, not only "Abrir".
           The page link stays the one focusable element; its ::after covers the card. */
        [class*="st-key-cic-start-"] {
            position: relative;
            transition: border-color 140ms ease, transform 140ms ease;
        }

        /* Streamlit wraps each element in a relatively positioned container, which would
           confine the overlay to the link's own line. */
        [class*="st-key-cic-start-"] [data-testid="stElementContainer"] {
            position: static;
        }

        [class*="st-key-cic-start-"] .stPageLink a::after {
            content: "";
            position: absolute;
            inset: 0;
            z-index: 1;
            border-radius: inherit;
        }

        [class*="st-key-cic-start-"]:hover {
            border-color: #C54B53;
            transform: translateY(-2px);
        }

        /* The top menu folds into this icon-only button well above phone widths (any
           narrow window or tablet), so it gets a visible label wherever it shows. */
        [data-testid="stExpandSidebarButton"][aria-label="Expand sidebar"] {
            display: flex;
            align-items: center;
            gap: 0.3rem;
            min-width: 4.5rem;
            min-height: 44px;
            padding-inline: 0.55rem;
        }

        [data-testid="stExpandSidebarButton"][aria-label="Expand sidebar"]::after {
            content: "Menú";
            color: inherit;
            font-size: 0.78rem;
            font-weight: 600;
        }

        @media (max-width: 640px) {
            [data-testid="stMainBlockContainer"] {
                padding: calc(3.75rem + 0.75rem) 0.85rem 2.5rem;
            }

            [data-testid="stHeadingWithActionElements"] h1 {
                font-size: 2.1rem;
            }

            [data-testid="stHeadingWithActionElements"] h2 {
                margin-top: 1.75rem;
            }

            [role="radiogroup"] button[role="radio"] {
                min-height: 44px;
                padding-inline: 0.65rem;
            }

            [role="tab"] {
                min-height: 44px;
                padding-block: 0.45rem;
            }

            [data-testid="stBaseButton-primary"],
            [data-testid="stBaseButton-secondary"],
            [data-testid="stBaseButton-tertiary"],
            [data-testid^="stBaseLinkButton-"] {
                min-height: 44px;
            }

            /* The main action of a form, under the thumb and as wide as the box above it.
               Streamlit sizes the button's wrappers to their content, so each level is
               stretched, not only the button. */
            [data-testid="stElementContainer"]:has(> [data-testid="stFormSubmitButton"]),
            [data-testid="stElementContainer"]:has(> * > [data-testid="stFormSubmitButton"]),
            div:has(> [data-testid="stFormSubmitButton"]),
            [data-testid="stFormSubmitButton"],
            [data-testid="stFormSubmitButton"] > div,
            [data-testid="stFormSubmitButton"] button,
            .st-key-cic-home-hero [data-testid="stBaseButton-primary"] {
                width: 100% !important;
            }

            [data-testid="stFormSubmitButton"] button,
            .st-key-cic-home-hero [data-testid="stBaseButton-primary"] {
                min-height: 48px;
            }

            /* Long Spanish words ("Microtecnología", lab names) must wrap, not overflow. */
            h1, h2, h3, [data-testid="stMetricLabel"] {
                overflow-wrap: anywhere;
                hyphens: auto;
            }

            /* Tabs scroll sideways instead of squeezing into unreadable labels. */
            [data-baseweb="tab-list"] {
                overflow-x: auto;
                scrollbar-width: none;
            }
        }

        /* All metric cards in a row share the height of the tallest (the one with a
           sparkline), so the row reads as one band instead of a jagged edge. */
        [data-testid="stHorizontalBlock"]:has(
            > [data-testid="stElementContainer"] > [data-testid="stMetric"]
        ) {
            align-items: stretch;
        }

        [data-testid="stHorizontalBlock"]
            > [data-testid="stElementContainer"]
            > [data-testid="stMetric"] {
            height: 100%;
        }

        /* Plotly never draws narrower than 150px: in a slimmer card the right end of the
           chart, its latest years, would be cut off. The row wraps instead, so the width
           goes on the wrapper the row lays out; on the card itself it would overlap. */
        [data-testid="stLayoutWrapper"]:has(> [class*="st-key-cic-year-card-"]) {
            min-width: 13rem;
        }

        /* A metric's description (the years and context beside a sparkline) wraps onto
           a second line in a narrow card instead of ending in "…". */
        div:has(> [data-testid="stMetricDeltaDescription"]) {
            flex-wrap: wrap;
            row-gap: 0.25rem;
        }

        [data-testid="stMetricDeltaDescription"],
        [data-testid="stMetricDeltaDescription"] [data-testid="stCaptionContainer"],
        [data-testid="stMetricDeltaDescription"] p {
            white-space: normal;
            overflow: visible;
            text-overflow: clip;
        }

        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                scroll-behavior: auto !important;
                transition-duration: 0.01ms !important;
            }

            [class*="st-key-cic-start-"]:hover {
                transform: none;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
