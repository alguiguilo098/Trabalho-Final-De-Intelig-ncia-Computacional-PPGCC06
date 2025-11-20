import kafka
import glob
import os

def unzip_files_in_directory(directory_path, kafka_topic, kafka_server):
    # Initialize Kafka producer
    producer = kafka.KafkaProducer(bootstrap_servers=[kafka_server])

    # Find all zip files in the specified directory
    zip_files = glob.glob(os.path.join(directory_path, '*.zip'))

    for zip_file in zip_files:
        with open(zip_file, 'rb') as f:
            file_data = f.read()
            # Send the file data to the specified Kafka topic
            producer.send(kafka_topic, file_data)
            print(f'Sent {zip_file} to Kafka topic {kafka_topic}')

    # Close the producer
    producer.close()
    

if __name__ == "__main__":
    zip_directory = "SementesZip"
    kafka_topic = "sementes zip"
    kafka_server = 'localhost:9092'
    unzip_files_in_directory(zip_directory, kafka_topic, kafka_server)

