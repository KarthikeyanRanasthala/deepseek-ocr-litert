buildscript {
    repositories {
        google()
        mavenCentral()
    }
    dependencies {
        // litertlm-android:0.21.0 contains Java 25 (class major version 69) bytecode;
        // override R8/D8 so AGP 8.9.1 dexes cleanly on JDK 17 + Gradle 8.11.1.
        classpath("com.android.tools:r8:9.6.3")
    }
}

plugins {
    id("com.android.application") version "8.9.1" apply false
    id("org.jetbrains.kotlin.android") version "2.4.0" apply false
}
