def load_yaml_config(filepath):
    """
    Parse un fichier YAML simple sans utiliser de bibliothèque externe.
    Retourne un dictionnaire Python classique.
    """
    config = {}
    current_section = None

    with open(filepath, 'r') as file:
        for line in file:
            line = line.split('#')[0]
            if not line.strip():
                continue
            indent_level = len(line) - len(line.lstrip())
            clean_line = line.strip()
            if clean_line.endswith(':') and indent_level == 0:
                current_section = clean_line[:-1]
                config[current_section] = {}
            elif ':' in clean_line:
                key, value = clean_line.split(':', 1)
                key = key.strip()
                value = value.strip()
                if value.isdigit():
                    value = int(value)
                else:
                    try:
                        value = float(value)
                    except ValueError:
                        value = value.strip("'\"")
                if current_section and indent_level > 0:
                    config[current_section][key] = value
                else:
                    config[key] = value
                    
    return config