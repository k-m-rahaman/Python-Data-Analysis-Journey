
# Association Rule Mining using Apriori

from itertools import combinations


def main():
    # Sample shopping transactions
    transactions = [
        {"Bread", "Milk"},
        {"Bread", "Diapers", "Beer", "Eggs"},
        {"Milk", "Diapers", "Beer", "Coke"},
        {"Bread", "Milk", "Diapers", "Beer"},
        {"Bread", "Milk", "Diapers", "Coke"},
        {"Milk", "Diapers", "Beer"},
        {"Bread", "Diapers", "Beer"},
        {"Bread", "Milk", "Diapers", "Beer", "Coke"}
    ]

    minimum_support = 0.30
    minimum_confidence = 0.60

    total_transactions = len(transactions)

    # Get all unique items
    items = sorted(set().union(*transactions))

    # Calculate frequent itemsets
    frequent_itemsets = {}

    for size in range(1, len(items) + 1):
        for combination in combinations(items, size):

            itemset = frozenset(combination)

            count = sum(
                itemset.issubset(transaction)
                for transaction in transactions
            )

            support = count / total_transactions

            if support >= minimum_support:
                frequent_itemsets[itemset] = support

    print("ASSOCIATION RULE MINING")
    print("-----------------------")

    print("Total transactions:", total_transactions)
    print("Minimum support:", minimum_support)
    print("Minimum confidence:", minimum_confidence)

    print("\nFREQUENT ITEMSETS")
    print("-----------------")

    for itemset, support in sorted(
        frequent_itemsets.items(),
        key=lambda item: (len(item[0]), sorted(item[0]))
    ):
        print(
            f"{set(itemset)} -> Support: {support:.2f}"
        )

    # Generate association rules
    rules = []

    for itemset, itemset_support in frequent_itemsets.items():

        if len(itemset) < 2:
            continue

        for size in range(1, len(itemset)):

            for combination in combinations(sorted(itemset), size):

                antecedent = frozenset(combination)
                consequent = itemset - antecedent

                antecedent_support = frequent_itemsets[antecedent]
                consequent_support = frequent_itemsets[consequent]

                confidence = itemset_support / antecedent_support

                lift = confidence / consequent_support

                if confidence >= minimum_confidence:
                    rules.append((
                        antecedent,
                        consequent,
                        itemset_support,
                        confidence,
                        lift
                    ))

    # Sort rules by lift
    rules.sort(
        key=lambda rule: rule[4],
        reverse=True
    )

    print("\nASSOCIATION RULES")
    print("-----------------")

    if not rules:
        print("No rules found.")
    else:
        for antecedent, consequent, support, confidence, lift in rules:
            print(
                f"{set(antecedent)} -> {set(consequent)}"
            )
            print(f"Support: {support:.2f}")
            print(f"Confidence: {confidence:.2f}")
            print(f"Lift: {lift:.2f}")
            print()


if __name__ == "__main__":
    main()
