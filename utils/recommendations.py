
def get_recommendations(
    average_consumption,
    peak_consumption,
    solar_generation
):

    recommendations = []

    if peak_consumption > average_consumption * 1.3:
        recommendations.append(
            "Shift flexible electricity usage away from peak-demand hours."
        )

    if solar_generation < average_consumption * 0.2:
        recommendations.append(
            "Explore whether additional rooftop solar generation is practical."
        )

    if average_consumption > 150:
        recommendations.append(
            "Review equipment efficiency and unnecessary standby consumption."
        )

    if not recommendations:
        recommendations.append(
            "Your simulated energy profile is relatively balanced. "
            "Continue monitoring consumption trends."
        )

    return recommendations
