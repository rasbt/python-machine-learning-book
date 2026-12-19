avg = round(row[0], 2) if row and row[0] is not None else 0.0

Explanation:
This statement checks whether the row contains a value and whether the first value is not None.

If a valid value exists, it rounds the value to 2 decimal places and stores it in the variable avg.

If the row is empty or the first value is None, it assigns 0.0 to avg.

Examples:
row = (45.678,)  -> avg = 45.68
row = (12.345,)  -> avg = 12.35
row = (None,)    -> avg = 0.0
row = None       -> avg = 0.0
row = ()         -> avg = 0.0
