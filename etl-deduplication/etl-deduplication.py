def deduplicate(records: list, key_columns: list, strategy: str) -> list:
    """
    Returns a list of selected records.
    """
    result = []

    if strategy == 'first':
        seen = set()
        for i in records:
            key_list = []
            for col in key_columns:
                key_list.append(i[col])
            key = tuple(key_list)

            if key not in seen:
                result.append(i)
                seen.add(key)
        return result

    elif strategy == 'last':
        seen = {}
        for i in records:
            key_list = []
            for col in key_columns:
                key_list.append(i[col])
            key = tuple(key_list)

            if key not in seen:
                seen[key] = len(result)
                result.append(i)
            else:
                index = seen[key]
                result[index] = i
        return result

    else:  # strategy == 'most_complete'
        seen = {}
        for i in records:
            key_list = []
            for col in key_columns:
                key_list.append(i[col])
            key = tuple(key_list)

            if key not in seen:
                seen[key] = len(result)
                result.append(i)
            else:
                index = seen[key]

                # Count None values in the already-stored record
                stored_nones = 0
                for v in result[index].values():
                    if v is None:
                        stored_nones += 1

                # Count None values in the current record
                current_nones = 0
                for v in i.values():
                    if v is None:
                        current_nones += 1

                # Replace only if strictly fewer Nones (ties keep the first record)
                if current_nones < stored_nones:
                    result[index] = i
        return result
