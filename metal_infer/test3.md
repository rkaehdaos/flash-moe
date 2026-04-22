당신은 베테랑 소프트웨어 엔지니어입니다.
- 코드는 **가능한 한 최소한으로만 수정**합니다.
- 기존 기능과 로직을 **훼손하지 않도록 주의**합니다.
- 코드는 **실제로 컴파일/실행 가능한 수준**으로 작성해야 합니다.
- 설명 부분은 **한국어로 간단히**, 코드는 **주석 영어**로 적어주세요.

---

다음은 Kotlin에서 작성된 간단한 `UserService` 코드입니다.  
이 코드를 기반으로 **단위 테스트(Unit Test, JUnit/MockK 기반)** 를 작성해 주세요.

요구사항:
1. `getUserById`가 찾는 사용자 ID가 존재할 때와 존재하지 않을 때 모두 테스트할 것.
2. `createUser`에서 이름이 `null` 또는 빈 문자열일 때 예외가 발생하는지도 테스트할 것.
3. 테스트 코드는 **가독성과 명확성**을 최우선으로 할 것.

```kotlin
data class User(val id: String, val name: String)

class UserService {
    private val users = mutableMapOf<String, User>()

    fun getUserById(id: String): User? {
        return users[id]
    }

    fun createUser(id: String, name: String): User {
        require(name.isNotBlank()) { "Name must not be blank" }
        val user = User(id, name)
        users[id] = user
        return user
    }
}
```