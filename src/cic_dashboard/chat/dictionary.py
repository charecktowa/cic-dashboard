"""The exact meaning of every field a chat tool returns, in Spanish.

The same text goes to the tool model and the answer model, so both read a number the same
way. It was found in testing: a column named "doctorate" counted 109 theses for one person,
40 as director and 69 on committees, and labeled as "tesis dirigidas" both models repeated
the wrong figure. Each field says what it counts and, where a model could misread it, what
it does not mean.

A tool may only return fields listed here: glossary() refuses unknown ones, so a new field
cannot reach a model without its meaning.
"""

from collections.abc import Iterable

FIELDS: dict[str, str] = {
    # Rows and works
    "n": "número de la fila; cítalo como [n] al usar ese dato",
    "nombre": "nombre de la persona como aparece en el catálogo del CIC",
    "laboratorio": (
        "laboratorio del CIC al que está adscrita la persona o el trabajo; null si no tiene uno "
        "registrado (por ejemplo, quien asesora tesis del CIC desde otra institución)"
    ),
    "titulo": "título del trabajo tal como fue registrado",
    "tipo": (
        "tipo de trabajo: tesis de maestría, tesis de doctorado, artículo, trabajo de congreso o "
        "proyecto; en OpenAlex, el tipo que registra OpenAlex (artículo, capítulo de libro, libro…)"
    ),
    "anio": "año registrado del trabajo; en proyectos, el último año de vigencia",
    "personas": "investigadores del CIC ligados al trabajo y, si se indica, su papel en él",
    "rol": (
        "papel de la persona en el trabajo, dicho como lo que hace: dirección o codirección de "
        "la tesis, comité tutorial, responsabilidad técnica o colaboración en el proyecto, o "
        "papel no registrado; escríbelo así («tiene la codirección»), no como cargo"
    ),
    # Theses: directing and sitting on a committee are counted apart
    "tesis_dirigidas_maestria": "tesis de maestría en las que es Director 1 o Director 2",
    "tesis_dirigidas_doctorado": "tesis de doctorado en las que es Director 1 o Director 2",
    "comite_maestria": "tesis de maestría en las que solo forma parte del comité tutorial",
    "comite_doctorado": "tesis de doctorado en las que solo forma parte del comité tutorial",
    "participaciones_maestria": (
        "tesis de maestría en las que participa como Director 1, Director 2 o comité tutorial; "
        "es una suma de papeles, no el número de tesis dirigidas"
    ),
    "participaciones_doctorado": (
        "tesis de doctorado en las que participa como Director 1, Director 2 o comité tutorial; "
        "es una suma de papeles, no el número de tesis dirigidas"
    ),
    # Publications and projects in the CIC catalog
    "articulos": "artículos en revista registrados en el catálogo del CIC",
    "congresos": "trabajos en congreso registrados en el catálogo del CIC",
    "publicaciones": "artículos más trabajos en congreso registrados en el catálogo del CIC",
    "proyectos": "proyectos de investigación del CIC en los que participa, con cualquier papel",
    "proyectos_responsable": "proyectos de investigación del CIC de los que es responsable técnico",
    "primer_anio_publicacion": (
        "año de su primera publicación registrada en el catálogo del CIC; no es su edad ni el "
        "año en que llegó al CIC"
    ),
    "ultimo_anio_publicacion": (
        "año de su publicación más reciente registrada en el catálogo del CIC"
    ),
    # SNII (Sistema Nacional de Investigadoras e Investigadores)
    "snii_vinculado": (
        "true si la persona aparece en el padrón del SNII consultado; false si no se encontró, "
        "lo que no significa que no pertenezca al SNII"
    ),
    "snii_nivel": "nivel en el SNII: Candidato, Nivel I, Nivel II, Nivel III o Emérito",
    "snii_vigencia": (
        "años de inicio y fin del nombramiento en el SNII; «por actualizar» si el padrón "
        "consultado aún no muestra la vigencia actual, lo que no significa que la haya perdido"
    ),
    "snii_corte": "corte del padrón del SNII consultado, por ejemplo «1.º semestre de 2026»",
    # OpenAlex (public bibliographic index)
    "openalex_vinculado": (
        "true si la persona tiene un perfil de OpenAlex enlazado; false si no, lo que no "
        "significa que no publique"
    ),
    "openalex_trabajos": (
        "trabajos indexados en OpenAlex en toda su trayectoria, también los hechos fuera del CIC"
    ),
    "openalex_citas": "citas que esos trabajos reciben según OpenAlex",
    "openalex_h_index": ("índice h según OpenAlex: h trabajos con al menos h citas cada uno"),
    # Rankings
    "metrica": "lo que mide el ranking",
    "fuente": "de dónde sale la cifra; no la atribuyas a otra",
    "alcance": (
        "qué trabajos cuenta el ranking; si la pregunta pedía un tema, di que el ranking no lo "
        "separa y cuenta todos"
    ),
    "personas_consideradas": "personas del CIC o del laboratorio, con y sin dato",
    "posicion": "lugar en el ranking; 1 es el valor más alto",
    "valor": "valor de la métrica para esa persona o laboratorio",
    "empatados_sin_mostrar": (
        "personas empatadas en el último lugar mostrado que no caben en la lista; decirlo"
    ),
    "con_dato": "personas o laboratorios con dato para la métrica, los únicos que se ordenan",
    "sin_dato": (
        "personas sin perfil vinculado para la métrica, que quedan fuera del ranking; menciónalo "
        "al dar el ranking"
    ),
    "ranking": "las personas ordenadas por la métrica, de mayor a menor valor",
    "desde_anio": "solo cuentan las publicaciones de ese año en adelante",
    # Search
    "busqueda": (
        "cómo se resolvió la búsqueda: «semántica» (por significado) o «por términos» "
        "(palabras exactas, menos precisa)"
    ),
    "terminos_reconocidos": "palabras de la búsqueda que aparecen en títulos del catálogo",
    "asesores_afines": (
        "personas cuyos trabajos se parecen más a la búsqueda, de la más afín a la menos; el "
        "orden no dice quién tiene más trabajos del tema"
    ),
    "laboratorios_afines": (
        "laboratorios cuyos trabajos se parecen más a la búsqueda, del más afín al menos; el "
        "orden no dice cuál tiene más trabajos del tema"
    ),
    "trabajo_mas_cercano": (
        "su trabajo más parecido a la búsqueda, como «tipo · título»; en un laboratorio, con las "
        "personas que lo hicieron"
    ),
    "otros_trabajos": (
        "sus trabajos más parecidos a la búsqueda, como «tipo · título (año)»; pueden tratar de "
        "otro tema: lo dice el título"
    ),
    "resumen_cercano": (
        "extracto breve del resumen en OpenAlex de trabajo_mas_cercano (la publicación tiene "
        "resumen disponible si preguntan de qué trata), útil para confirmar si el trabajo "
        "realmente trata del tema pedido; no lo copies en respuestas de búsqueda"
    ),
    "tipo_y_titulo": "un trabajo del laboratorio, como «tipo · título (año)»",
    "personas_del_trabajo": (
        "las personas del CIC que hicieron ese trabajo, sean o no de ese laboratorio; no se lo "
        "atribuyas a nadie más"
    ),
    "terminos_coincidentes": "términos de la búsqueda que aparecen en sus títulos",
    # People
    "encontrado": (
        "false si ningún nombre del catálogo coincide con lo pedido; no supongas de quién se "
        "trata ni inventes datos"
    ),
    "candidatos": (
        "nombres del catálogo que coinciden con lo pedido; pregunta a cuál se refiere en vez "
        "de elegir uno"
    ),
    "perfil": "datos de la persona en el catálogo del CIC, en el SNII y en OpenAlex",
    "temas": "términos más característicos de sus títulos en el catálogo del CIC",
    "trabajos_recientes": (
        "sus artículos, trabajos en congreso y proyectos más recientes en el catálogo del CIC"
    ),
    # Labs
    "investigadores": "investigadores adscritos al laboratorio en el catálogo del CIC",
    "tesis": "tesis registradas en el laboratorio, de maestría y doctorado",
    "tesis_doctorado": "tesis de doctorado registradas en el laboratorio",
    "proporcion_doctorado": "tesis de doctorado entre el total de tesis del laboratorio, de 0 a 1",
    "publicaciones_recientes": "publicaciones del laboratorio en los últimos cinco años",
    "publicaciones_por_persona": "publicaciones del laboratorio entre las personas que lo integran",
    "laboratorios": "los laboratorios comparados",
    "valores_mas_altos": (
        "qué laboratorio tiene el valor más alto de cada medida entre los comparados; solo de "
        "estos puedes decir que son el primero, el mayor o que destacan en ella"
    ),
    "medida": "la medida, dicha con palabras",
    "snii_registrados": (
        "investigadores del laboratorio con nivel registrado en el padrón del SNII "
        "consultado, aunque su vigencia esté por actualizar; quien no se encontró no cuenta, "
        "lo que no significa que no pertenezca"
    ),
    "snii_por_nivel": "cuántos de los investigadores con nivel registrado hay en cada nivel",
    "investigadores_en_nivel": "investigadores del laboratorio en ese nivel del SNII",
    "openalex_vinculados": "investigadores del laboratorio con perfil de OpenAlex enlazado",
    "openalex_citas_suma": (
        "suma de las citas en OpenAlex de sus investigadores vinculados; un trabajo con dos "
        "de ellos cuenta dos veces"
    ),
    # Topic trends
    "periodo_reciente": "años del periodo reciente, por ejemplo «2022–2025»; solo años "
    "completos: el año en que se consultó el catálogo es parcial y no entra",
    "periodo_anterior": "años del periodo anterior, de la misma duración",
    "crecen": "términos que aparecen en una proporción mayor de títulos en el periodo reciente",
    "bajan": "términos que aparecen en una proporción menor de títulos en el periodo reciente",
    "mas_frecuentes_reciente": "términos que usan más títulos del periodo reciente, de más a menos",
    "mas_frecuentes_anterior": "términos que usan más títulos del periodo anterior, de más a menos",
    "termino": "palabra o par de palabras de los títulos, sin acentos",
    "cambio_puntos": (
        "diferencia, en puntos porcentuales, entre la proporción de títulos con el término "
        "en el periodo reciente y en el anterior"
    ),
    "titulos_periodo_reciente": "títulos del periodo reciente que usan el término",
    "titulos_periodo_anterior": "títulos del periodo anterior que usan el término",
    # Collaborations
    "colaboradores": "personas con las que comparte más tesis, de más a menos",
    "otra_persona": "la otra persona de la pareja",
    "tesis_compartidas": (
        "tesis en las que ambas personas participan, como director o en el comité tutorial"
    ),
    "parejas": "las parejas de personas que comparten más tesis en el CIC",
    "laboratorios_vinculados": "laboratorios con los que comparte trabajo, de más a menos",
    "totales_por_laboratorio": (
        "suma completa de trabajos compartidos con cada otro laboratorio antes de recortar "
        "la lista por tipo de vínculo"
    ),
    "tipo_vinculo": (
        "qué comparten: «Artículos y congresos», «Proyectos» o «Codirección de tesis» (una "
        "persona de un laboratorio codirige una tesis del otro)"
    ),
    "laboratorios_que_mas_comparten": (
        "los laboratorios que más trabajos comparten con otros, de más a menos"
    ),
    "publicaciones_compartidas": "artículos y congresos que comparte con otros laboratorios",
    "proyectos_compartidos": "proyectos que comparte con otros laboratorios",
    "codirecciones_compartidas": "tesis codirigidas entre ese laboratorio y otro",
    "total_compartidos": (
        "suma de los tres anteriores; un trabajo entre tres laboratorios cuenta una vez por "
        "cada uno de los otros"
    ),
    "laboratorios_distintos": "con cuántos laboratorios distintos comparte algún trabajo",
    "trabajos_compartidos": "cuántos trabajos de ese tipo comparten los dos laboratorios",
    # Lists of works (list_works)
    "tipo_trabajo": (
        "qué se listó: publicaciones (artículos y congresos), articulos, congresos, proyectos, "
        "tesis (de maestría y doctorado), tesis_maestria, tesis_doctorado u openalex"
    ),
    "persona_consultada": "la persona cuyos trabajos se listan",
    "laboratorio_consultado": (
        "el laboratorio cuyos trabajos se listan: los de sus integrantes y, en tesis, las "
        "registradas en él"
    ),
    "total_trabajos": (
        "cuántos trabajos cumplen la búsqueda en total; «trabajos» muestra solo los primeros, "
        "así que no digas que son todos si total_trabajos es mayor"
    ),
    "mas_citados_guardados": (
        "cuántos trabajos de OpenAlex hay guardados aquí: solo los más citados de cada persona, "
        "hasta 25. No es cuántos tiene; ese total es openalex_trabajos"
    ),
    "solo_las_que_dirige": "true si «trabajos» muestra solo los que la persona encabeza",
    "total_responsable": (
        "de esos proyectos, en cuántos la persona consultada tiene la responsabilidad técnica, "
        "es decir, los que ha dirigido"
    ),
    "total_colaboracion": "de esos proyectos, en cuántos la persona participa sin encabezarlos",
    "trabajos_mostrados": "cuántos de esos trabajos se muestran aquí, los primeros",
    "trabajos": (
        "los trabajos, del más reciente al más antiguo (en OpenAlex, del más citado al menos "
        "citado, salvo que se pidan los recientes); las tesis no tienen año en el catálogo"
    ),
    "total_dirigidas": (
        "de esas tesis, en cuántas la persona consultada tiene la dirección o la codirección; "
        "esas van primero en «trabajos»"
    ),
    "total_comite": "de esas tesis, en cuántas la persona solo forma parte del comité tutorial",
    "revista": "revista, libro o congreso donde se publicó, según OpenAlex",
    "citas": "citas que recibe ese trabajo según OpenAlex",
    "doi": (
        "identificador DOI del trabajo; no lo escribas en el texto: la página lo enlaza en las "
        "fuentes"
    ),
    "resumen": (
        "resumen (abstract) del trabajo en OpenAlex, o null si no está disponible; cuando "
        "existe, resume en español de qué trata el trabajo usando solo este texto y citando [n]"
    ),
    "temas_openalex": "temas generales que OpenAlex asigna a ese trabajo",
    # Curated catalog views (query_catalog)
    "vista": (
        "vista curada consultada en el catálogo: «personas», «resumen_cic», "
        "«produccion_anual» o «revistas»"
    ),
    "total_coincidencias": (
        "cuántas personas del CIC cumplen los filtros pedidos; la lista incluye a todas sin "
        "recortar a nadie"
    ),
    "integrantes": "lista completa de personas del CIC que cumplen la consulta",
    "snii_nivel_filtrado": (
        "nivel del SNII aplicado como filtro («cualquiera» significa cualquier nivel registrado "
        "en el padrón consultado)"
    ),
    "filtro_metrica": "métrica sobre la que se aplicó el umbral mínimo",
    "valor_minimo": "valor mínimo exigido en la métrica filtrada",
    "agrupar_por": "criterio usado para agrupar y contar personas («laboratorio» o «snii_nivel»)",
    "grupos": "conteo de personas del CIC por grupo",
    "personas_en_grupo": "cantidad de personas del CIC en ese grupo",
    "totales": (
        "totales generales deduplicados de todo el CIC (cada obra cuenta una sola vez aunque "
        "participen varios laboratorios)"
    ),
    "idiomas": "proporción de títulos registrados en inglés por tipo de trabajo en el catálogo",
    "titulos_totales": "títulos de ese tipo con idioma identificado en el catálogo del CIC",
    "titulos_en_ingles": "títulos de ese tipo escritos en inglés",
    "porcentaje_ingles": "porcentaje de títulos de ese tipo escritos en inglés",
    "resumen_laboratorio": "cifras generales del laboratorio consultado en el catálogo del CIC",
    "temas_distintivos": (
        "términos frecuentes en los títulos de ese laboratorio y poco comunes en el resto del CIC"
    ),
    "titulos_en_lab": "títulos de ese laboratorio que usan el término",
    "titulos_en_cic": "títulos de todo el CIC que usan el término",
    "veces_mas_frecuente": (
        "cuántas veces más frecuente es el término en ese laboratorio frente al resto del CIC"
    ),
    "serie_anual": "producción por año en orden cronológico",
    "total_periodo": "total de publicaciones en los años mostrados en serie_anual",
    "total_articulos_periodo": "total de artículos en revista en los años mostrados",
    "total_congresos_periodo": "total de trabajos en congreso en los años mostrados",
    "total_trabajos_periodo": "total de trabajos indexados en OpenAlex en los años mostrados",
    "total_citas_periodo": "total de citas en OpenAlex en los años mostrados",
    "anio_pico": "año con mayor producción dentro de los años mostrados",
    "valor_pico": "producción registrada en el año con mayor producción",
    "ultimo_anio_parcial": (
        "año en que se consultó el catálogo; sus datos son parciales porque el año no había "
        "terminado"
    ),
    "revistas": "revistas, congresos o series editoriales con más publicaciones, de más a menos",
    "total_revistas_distintas": (
        "cantidad total exacta de revistas o congresos distintos en el catálogo del CIC"
    ),
    "total_revistas_distintas_al_menos": (
        "cota inferior de revistas o congresos distintos en OpenAlex (cada consulta agrupada "
        "almacena como máximo 200 grupos principales tras filtrar nombres vacíos o duplicados)"
    ),
    "total_revistas_truncado": (
        "indica que la muestra de revistas de OpenAlex proviene de una consulta acotada a 200 "
        "grupos y puede haber más revistas distintas sin incluir"
    ),
    "primer_anio": "primer año registrado con publicación en esa revista o congreso",
    "ultimo_anio": "último año registrado con publicación en esa revista o congreso",
    # Errors
    "error": (
        "por qué la herramienta no pudo responder; corrige los argumentos o explícaselo a la "
        "persona usuaria, sin inventar el dato"
    ),
}


class UndocumentedFieldError(KeyError):
    """A tool returned a field the dictionary does not explain."""


def glossary(fields: Iterable[str]) -> str:
    """The meaning of `fields`, one per line, in the order given and without repeats."""
    unique = list(dict.fromkeys(fields))
    missing = [field for field in unique if field not in FIELDS]
    if missing:
        raise UndocumentedFieldError(f"Fields without a meaning: {', '.join(missing)}")
    return "\n".join(f"- {field}: {FIELDS[field]}" for field in unique)
