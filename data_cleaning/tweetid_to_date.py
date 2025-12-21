import datetime

def tweetid_to_datetime(tweet_id):
    twitter_epoch = 1288834974657  # in milliseconds
    timestamp_ms = (int(tweet_id) >> 22) + twitter_epoch
    return datetime.datetime.utcfromtimestamp(timestamp_ms / 1000)

# Example usage
# tweet_id = 682712873332805633
tweet_id = 716352771209887744
print(tweetid_to_datetime(tweet_id))
